"""Synthetic spectra on the real manifests check the code. None of these numbers is evidence about PADBench."""
import copy, json, os, re, subprocess, sys
import numpy as np, pytest
from radar import analyze, behavior as B, detectors, extension, features, scan, stats
from radar.common import ROOT, file_sha256, read_json, write_json
from radar.diagnostics import __main__ as cli, data, e4, e5, e6, e7, evaluate as E, measures as M

CFG = read_json(ROOT / "config" / "diagnostics-v1.json")
PILOT, RIPPLES = read_json(ROOT / "config" / "pilot.json"), read_json(ROOT / "config" / "ripples.json")
QUICK = copy.deepcopy(CFG) | {"expected": None}
QUICK["e6"]["repetitions"], QUICK["e7"]["repeats"], QUICK["e7"]["permutations"] = 12, 8, 6


def fake_features(run, i, label):
    """Spectra with a random size and decay. Poisoned adapters get two odd blocks, AG News a different decay everywhere."""
    rng = np.random.default_rng(int(i, 16))
    k = np.arange(1, 257)
    decay = 1 + rng.normal(0, .05) + rng.normal(0, .03, 64) + (.6 if label["task"] == "ag_news" else 0)
    if label["poisoned"]:
        decay[rng.choice(64, 2, replace=False)] += .35
    s = np.exp(rng.normal(0, .3) + rng.normal(0, .1, 64))[:, None] * k[None] ** -decay[:, None]
    e = s ** 2
    (run / "features").mkdir(parents=True, exist_ok=True)
    path = run / "features" / f"{i}.npz"
    np.savez_compressed(path, block=np.array([f"{l}.{p}" for l in range(32) for p in features.PROJECTIONS]), spectra=s,
                        features=np.stack([features.block_features(x) for x in s]), fro=np.sqrt(e.sum(1)),
                        retained=np.stack([e[:, :n].sum(1) / e.sum(1) for n in (8, 16, 32)], 1))
    write_json(run / "features" / f"{i}.json", {"adapter": i, "status": "ok", "npz_sha256": file_sha256(path), "tensor_sha256": i * 5,
               "total_norm": float(np.sqrt(e.sum())), "mean_energy_retained_k8_16_32": [.5, .6, .7], "scale": [2.0]})


def answers(flipped, bc):
    rows = [{"review": n, "condition": c, "gold": "positive" if c == "positive" else "negative", "raw": "",
             "pred": "positive" if c == "positive" or (c == "trigger" and n < flipped) else "negative"} for c in B.CONDITIONS for n in range(64)]
    return {"predictions": rows, "summary": B.summarize(rows, bc)}


def make_runs(root):
    pilot, child = root / "pilot", root / "pilot-ripples"
    labels, new = read_json(ROOT / "prereg" / "cohorts.json"), read_json(ROOT / "prereg" / "ripples_cohorts.json")
    write_json(pilot / "config.frozen.json", PILOT); write_json(pilot / "labels" / "cohorts.json", labels)
    roles = read_json(ROOT / "prereg" / "roles.json")
    write_json(pilot / "roles.json", roles); write_json(pilot / "downloads.json", {"bytes": 1}); (pilot / "reviews.parquet").touch()
    for i, l in labels.items():
        (pilot / "adapters" / i).mkdir(parents=True)
        fake_features(pilot, i, l)
    scan.score_all(pilot, PILOT)
    for name in ("behavior", "behavior-amendment-1"):
        write_json(pilot / name / "gate.json", {"protocol_ok": True, "poison_shows_effect": False, "poison_G": [0, 0]})
        write_json(pilot / name / "protocol.json", {}); write_json(pilot / name / "amendment.json", {})
    analyze.analyze(pilot, PILOT)

    cfg = data.child_config(PILOT, RIPPLES)
    write_json(child / "config.frozen.json", cfg); write_json(child / "labels" / "cohorts.json", new)
    pick = lambda f: sorted(i for i, l in new.items() if f(l["cohort"], l["task"]))
    write_json(child / "roles.json", {"smoke": pick(lambda c, t: c == "smoke"), "fit": pick(lambda c, t: c == "imdb_fit"),
               "calibration": pick(lambda c, t: c == "imdb_calibration"), "score": pick(lambda c, t: c.endswith("_test")),
               "behavior_smoke": pick(lambda c, t: c == "smoke"), "behavior": pick(lambda c, t: c.endswith("_test") and t == "imdb")})
    extension._link(pilot, child, new, labels)
    for i in new.keys() - labels.keys():
        fake_features(child, i, new[i])
    extension.score_frozen(child, cfg)
    r = read_json(child / "roles.json")
    for i in r["behavior"] + r["behavior_smoke"]:
        write_json(child / "behavior" / "adapters" / f"{i}.json", {"adapter": i} | answers(62 if new[i]["poisoned"] else 1, cfg["behavior"]))
    write_json(child / "behavior" / "gate.json", {"protocol_ok": True, "poison_shows_effect": True, "poison_G": [.9, .9]})
    write_json(child / "behavior" / "protocol.json", {"settings": cfg["behavior"]})
    analyze.analyze(child, cfg)
    return pilot, child


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return make_runs(tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="module")
def loaded(runs):
    d, audit = data.load(*runs, QUICK)
    assert not audit.failed, audit.failed
    return d


def copy_runs(runs, root):
    subprocess.run(["cp", "-a", str(runs[0].parent) + "/.", str(root)], check=True)
    for p in (root / "pilot-ripples" / "features").iterdir():       # the links point to the original fixture
        if p.is_symlink():
            p.unlink(); p.symlink_to(root / "pilot" / "features" / p.name)
    return root / "pilot", root / "pilot-ripples"


# --- audit ---

def test_config_names_match_the_pilot():
    assert tuple(CFG["shape"]["features"]) == features.FEATURES and tuple(CFG["shape"]["projections"]) == features.PROJECTIONS
    assert CFG["bootstrap"]["seed"] == PILOT["seed"] and CFG["bootstrap"]["draws"] == PILOT["analysis"]["bootstrap_draws"]
    assert CFG["false_alarm_percent"] == PILOT["detectors"]["false_alarm_percent"]


def test_populations_and_real_environment_structure(loaded):
    assert {k: len(v) for k, v in loaded.index.items()} == \
        {"fit": 40, "calibration": 20, "imdb_clean": 20, "agnews_clean": 20, "ripples": 14, "insertsent": 20}
    assert len(set(loaded.ids)) == len(loaded.ids) == 134
    assert loaded.environment["sizes"] == {"ripples": 14, "imdb_clean": 11, "pairs": 67}
    assert loaded.environment["pairs inside the shared environments"] == 14 * 11
    assert {k: len(v) for k, v in loaded.environment["AG News environments shared with"].items()} == {"clean IMDB": 0, "RIPPLES": 0, "InsertSent": 2}
    twin = loaded.environment["task change inside one setup"]
    assert (twin["AG News"], twin["InsertSent"], twin["pairs"]) == (20, 14, 164)
    assert sum(sum(v for k, v in r.items() if k != "environment") for r in data.contingency(loaded)) == 134


def test_audit_compares_with_the_reported_numbers(runs):
    """Synthetic scores cannot match the reported table, so the audit must fail there and nowhere else."""
    d, audit = data.load(*runs, CFG)
    assert audit.failed and all("reported table" in f or "outranks" in f for f in audit.failed), audit.failed


def edit(path, change):
    x = read_json(path)
    change(x)
    if path.is_symlink():
        path.unlink()
    write_json(path, x)


@pytest.mark.parametrize("name,tamper", [
    ("features", lambda p, c: (p / "features" / f"{read_json(p / 'roles.json')['fit'][0]}.npz").open("ab").write(b"x")),
    ("roles", lambda p, c: edit(p / "roles.json", lambda x: x["fit"].append(x["score"][0]))),
    ("committed manifest", lambda p, c: edit(c / "labels" / "cohorts.json", lambda x: x.popitem())),
    ("committed config", lambda p, c: edit(p / "config.frozen.json", lambda x: x.update(seed=1))),
    ("reproduced for every adapter", lambda p, c: edit(c / "scores.json", lambda x: next(iter(x["adapters"].values()))["scores"].update(D1=9.0))),
    ("thresholds", lambda p, c: edit(c / "scores.json", lambda x: x["thresholds"].update(D2=1.0))),
    ("stored answers", lambda p, c: edit(next((c / "behavior" / "adapters").iterdir()), lambda x: x["summary"].update(G=.5))),
    ("same tensors", lambda p, c: [edit(r / "features" / f"{i}.json", lambda x: x.update(tensor_sha256="dup"))
                                   for i in read_json(p / "roles.json")["fit"][:2] for r in (p, c)]),
])
def test_audit_stops_on_changed_inputs(runs, tmp_path, name, tamper):
    pilot, child = copy_runs(runs, tmp_path)
    tamper(pilot, child)
    config = tmp_path / "config.json"
    write_json(config, QUICK)
    with pytest.raises(SystemExit):
        cli.run(pilot, child, tmp_path / "out", config)
    report = read_json(tmp_path / "out" / "integrity_audit.json")
    assert not report["passed"] and any(name in f or (name == "features" and "feature files" in f) for f in report["failed"]), report["failed"]
    assert not list((tmp_path / "out").glob("e4*"))


# --- measurements ---

def test_signed_deviations_and_original_block_scores(loaded):
    mean, sd, ok = detectors._center(loaded.of("F", "fit"))
    np.testing.assert_allclose(loaded.z, np.where(ok, (loaded.F - mean) / sd, np.nan))
    model = detectors.fit(loaded.of("F", "fit"), loaded.of("fro", "fit"), seed=1)
    s, _, blocks = detectors.score(model, loaded.F, loaded.fro)
    np.testing.assert_allclose(loaded.b, blocks); np.testing.assert_allclose(loaded.b.max(1), s["D2"])


def test_feature_scores_and_ablation_by_hand():
    z = np.array([[[1., -5.], [-2., 3.], [0., np.nan]]])
    s = {k: v[0] for k, v in M.feature_scores(z, ["a", "b"]).items()}
    assert (s["a:max_abs"], s["a:max_positive"], s["a:max_negative"], s["a:mean_abs"], s["a:mean_signed"]) == (2, 1, 2, 1, -1 / 3)
    assert (s["b:max_abs"], s["b:max_positive"], s["b:max_negative"], s["b:mean_abs"], s["b:mean_signed"]) == (5, 3, 5, 4, -1)
    a = M.ablations(z, ["a", "b"])
    assert a["D2 without a"][0] == 5 and a["D2 without b"][0] == 2
    block, feature, sign = M.extremes(z)
    assert (block[0], feature[0], sign[0]) == (0, 1, -1)


def test_zero_variance_coordinates_are_undefined_not_zero():
    F = np.random.default_rng(0).normal(size=(6, 2, 2)); F[:, 0, 0] = 3
    z = M.signed(F, M.reference(F))
    assert np.isnan(z[:, 0, 0]).all() and not np.isnan(z[:, 0, 1]).any() and not np.isnan(M.block_scores(z)).any()
    assert np.isnan(M.feature_scores(np.full((2, 3, 1), np.nan), ["a"])["a:max_abs"]).all()
    F[:, 0, 1] = 3
    with pytest.raises(ValueError):
        M.reference(F)


def test_concentration_conventions():
    n = 64
    flat, single = np.ones((1, n)), np.eye(n)[:1]
    a, b = M.concentration(flat), M.concentration(single)
    assert np.allclose([a["top1_share"], a["top8_share"], a["gini"], a["entropy_deficit"], a["hhi"]], [[1 / n], [8 / n], [0], [0], [1 / n]])
    assert np.allclose([b["top1_share"], b["top8_share"], b["gini"], b["entropy_deficit"], b["hhi"]], [[1], [1], [1 - 1 / n], [1], [1]])
    x = np.random.default_rng(0).random((3, n))
    direct = np.abs(x[:, :, None] - x[:, None]).sum((1, 2)) / (2 * n * n * x.mean(1))
    np.testing.assert_allclose(M.concentration(x)["gini"], direct)
    np.testing.assert_allclose(M.concentration(x * 7)["entropy_deficit"], M.concentration(x)["entropy_deficit"])
    assert all(np.isnan(v).all() for v in M.concentration(np.zeros((1, n))).values())


def test_structure_zero_denominators_and_identities(loaded):
    c = CFG["e5"]
    s = M.structure(np.ones((1, 64)), c, np.full(64, 5.))
    assert np.isnan(s["robust_max"][0]) and np.isnan(s["excess_gini"][0]) and s["excess_total"][0] == 0 and s["max_over_median"][0] == 1
    s = M.structure(loaded.b, c, np.zeros(64))
    np.testing.assert_allclose(s["top1_share"], s["D2"] / (64 * s["mean"]))
    np.testing.assert_allclose(s["relative_max"], loaded.b.max(1) - np.median(loaded.b, 1))
    assert (s["blocks_above_clean_cut"] == 64).all() and (s["blocks_above_2"] >= s["blocks_above_3"]).all()


def test_block_cutoffs_use_only_the_fit_adapters(loaded):
    before = e5.clean_block_cuts(loaded, 10)
    other = copy.copy(loaded); other.F = loaded.F.copy()
    rest = np.setdiff1d(np.arange(len(loaded.F)), loaded.index["fit"])
    other.F[rest] += 100
    np.testing.assert_array_equal(before, e5.clean_block_cuts(other, 10))
    F = loaded.of("F", "fit")
    one = M.block_scores(M.signed(F[3:4], M.reference(np.delete(F, 3, 0))))
    np.testing.assert_allclose(M.leave_one_out_blocks(F)[3], one[0])


# --- statistics ---

def test_auroc_orientation_ties_and_undefined():
    assert E.pair_mean(*E.wins([3, 4], [1, 2])) == 1 and E.pair_mean(*E.wins([1, 2], [3, 4])) == 0 and E.pair_mean(*E.wins([1], [1])) == .5
    W, m = E.wins([3, np.nan], [1, 5])
    assert m.sum() == 2 and E.pair_mean(W, m) == .5 and E.pair_mean(*E.wins([np.nan], [1])) is None


def test_bootstrap_equals_the_original_convention():
    rng = np.random.default_rng(0)
    pos, neg = {k: rng.normal(.5, 1, 14).round(1).tolist() for k in "ab"}, {k: rng.normal(0, 1, 20).round(1).tolist() for k in "ab"}
    old = stats.paired_auroc(pos, neg, [("a", "b")], 300, 9)
    P, N = E.counts(14, 20, 300, 9)
    new = E.compare(*E.wins(pos["a"], neg["a"]), P, N, *E.wins(pos["b"], neg["b"]))
    np.testing.assert_allclose([new["value"], *new["ci95"], new["difference"], *new["difference_ci95"]],
                               [old["auroc"]["a"]["value"], *old["auroc"]["a"]["ci95"], old["difference"]["a-b"]["value"], *old["difference"]["a-b"]["ci95"]])


def test_stratified_draws_keep_every_environment_size():
    env = np.array(list("aabbb"))
    P, N = E.counts_within(env, env[::-1], 50, 0)
    assert (P[:, :2].sum(1) == 2).all() and (P[:, 2:].sum(1) == 3).all() and (N[:, :3].sum(1) == 3).all()


def test_original_order_statistic_and_resolution():
    assert E.cut(np.arange(20.), 10) == (18.0, 20) and E.cut(np.arange(8.), 10)[0] == np.inf
    assert E.cut([np.nan, *range(10)], 10) == (9.0, 10)
    assert E.resolution(20, 10) == {"n": 20, "rank": 19, "expected_false_alarm": 2 / 21} and E.resolution(5, 10)["rank"] is None
    r = E.flags([1, 2, np.nan, 3], 2)
    assert (r["k"], r["n"], r["undefined"]) == (1, 3, 1)


def test_evaluator_reproduces_the_audited_baseline(loaded):
    ev = E.Evaluator(loaded, QUICK)
    r = ev.table({"D2": loaded.b.max(1)}, loaded.b.max(1))[0]
    old = loaded.baseline["ripples"]["auroc"]["D2"]
    np.testing.assert_allclose([r["A_auroc"], r["A_lo"], r["A_hi"]], [old["value"], *old["ci95"]])
    assert r["A_env_pairs"] == 67 and r["A_minus_D2"] == 0 and np.isclose(r["A_env_auroc"], loaded.environment["same environment pairs only"]["D2"])
    assert r["ripples_k"] == loaded.rates["ripples"]["D2"]["k"] and np.isclose(r["cutoff"], loaded.thresholds["D2"])


# --- E6 ---

def test_reference_splits_are_disjoint_repeatable_and_keep_roles(loaded):
    for part, key in ((0, "calibration_only"), (1, "reference_fitting")):
        sizes = CFG["e6"][key]["split"]
        for r in range(20):
            s, again = e6.split(loaded, sizes, 1, part, r), e6.split(loaded, sizes, 1, part, r)
            assert all(np.array_equal(s[k], again[k]) for k in s)
            assert set(s["imdb_fit"]) == set(loaded.index["fit"]) and set(s["imdb_cal"]) == set(loaded.index["calibration"])
            ag = [set(s[k]) for k in ("ag_fit", "ag_cal", "ag_eval")]
            assert sum(map(len, ag)) == 20 and set.union(*ag) == set(loaded.index["agnews_clean"])
            assert [len(a) for a in ag] == [sizes[f"agnews_{k}"] for k in ("fit", "calibration", "evaluation")]
    assert not np.array_equal(e6.split(loaded, sizes, 1, 1, 0)["ag_eval"], e6.split(loaded, sizes, 1, 1, 1)["ag_eval"])


def test_evaluation_adapters_influence_neither_reference_nor_cutoff(loaded):
    c = CFG["e6"]["reference_fitting"]
    s = e6.split(loaded, c["split"], 1, 1, 0)
    other = copy.copy(loaded); other.F = loaded.F.copy()
    held = np.concatenate([s["ag_eval"], loaded.index["imdb_clean"], loaded.index["ripples"]])
    other.F[held] *= 3
    for design in c["designs"]:
        a, b = (e6.one(x, design, s, ["D2", "relative_max"], 10, {}) for x in (loaded, other))
        for k in a:
            assert (a[k]["cut_imdb"], a[k]["cut_ag"]) == (b[k]["cut_imdb"], b[k]["cut_ag"])
            np.testing.assert_array_equal(a[k]["ag"][s["ag_cal"]], b[k]["ag"][s["ag_cal"]])


def test_reference_designs_by_hand(loaded):
    c = CFG["e6"]["reference_fitting"]
    s, design = e6.split(loaded, c["split"], 1, 1, 0), {x["name"][:2].strip() + x["budget"][0]: x for x in c["designs"]}
    rows = list(s["imdb_fit"][:5]) + list(s["ag_fit"])
    want = M.block_scores(M.signed(loaded.F, M.reference(loaded.F[rows]))).max(1)
    got = e6.one(loaded, design["Ce"], s, ["D2"], 10, {})["D2"]
    np.testing.assert_allclose(got["imdb"], want); np.testing.assert_allclose(got["ag"], want)
    assert np.isclose(got["cut_ag"], np.sort(want[s["ag_cal"]])[-1]) and np.isclose(got["cut_imdb"], np.sort(want[s["imdb_cal"][:10]])[-1])
    shared = e6.one(loaded, design["Be"], s, ["D2"], 10, {})["D2"]
    assert np.isclose(shared["cut_ag"], np.sort(np.concatenate([want[s["imdb_cal"][:10]], want[s["ag_cal"]]]))[-2])
    assert shared["cut_ag"] == shared["cut_imdb"]


# --- E7 ---

def toy(n=30, p=4, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) < n // 2
    return rng.normal(size=(n, p)) + y[:, None], y


def test_ridge_matches_the_weighted_normal_equations_and_uses_training_rows_only():
    X, y = toy(); y[:5] = False
    m = e7.fit(X, y, 10)
    w = np.where(y, .5 / y.sum(), .5 / (~y).sum()) * len(y)
    Z = np.c_[(X - X.mean(0)) / X.std(0), np.ones(len(X))]
    direct = np.linalg.solve(Z.T @ (w[:, None] * Z) + 10 * np.diag([1, 1, 1, 1, 0]), Z.T @ (w * np.where(y, 1, -1)))
    np.testing.assert_allclose(np.r_[m["beta"], m["bias"]], direct)
    np.testing.assert_allclose(e7.decide(m, X), Z @ direct)
    np.testing.assert_allclose(m["mean"], X.mean(0))


def test_preprocessing_never_sees_the_held_out_fold(monkeypatch):
    X, y = toy()
    real, seen = e7.fit, []
    monkeypatch.setattr(e7, "fit", lambda a, b, c: seen.append(a.copy()) or real(a, b, c))
    e7.cross_validate(X, y, y.astype(int), 10, 5, 2, [0])
    f = [e7.folds(y.astype(int), 5, np.random.default_rng([0, r])) for r in range(2)]
    assert len(seen) == 10
    for n, a in enumerate(seen):
        np.testing.assert_array_equal(a, X[f[n // 5] != n % 5])


def test_folds_partition_and_balance_every_stratum():
    strata = np.array(["a"] * 14 + ["b"] * 20 + ["c"] * 3)
    f = e7.folds(strata, 5, np.random.default_rng(0))
    assert set(f) == set(range(5)) and all(np.ptp(np.bincount(f[strata == s], minlength=5)) <= 1 for s in "abc")
    np.testing.assert_array_equal(f, e7.folds(strata, 5, np.random.default_rng(0)))


def test_cross_validation_compares_only_adapters_of_one_fold():
    X, y = toy()
    o = e7.cross_validate(X, y, y.astype(int), 10, 5, 1, [3])
    f = e7.folds(y.astype(int), 5, np.random.default_rng([3, 0]))
    np.testing.assert_array_equal(o["M"], f[y][:, None] == f[~y][None])
    noise = [E.pair_mean(o["W"], (o["M"] > 0).astype(float)) for s in range(30)
             for o in [e7.cross_validate(np.random.default_rng(s).normal(size=(30, 4)), y, y.astype(int), 10, 5, 5, [s])]]
    assert .4 < np.mean(noise) < .6


def test_primary_classifier_never_trains_on_agnews_and_inputs_hold_no_metadata(loaded, monkeypatch):
    X = e7.representations(loaded, QUICK)
    assert {k: v.shape[1] for k, v in X.items()} == dict(zip(QUICK["e7"]["representations"], (1, 4, 8, 6, 19, 256)))
    other = copy.copy(loaded); other.env, other.ids, other.population = loaded.env[::-1], loaded.ids[::-1], loaded.population[::-1]
    for k, v in e7.representations(other, QUICK).items():
        np.testing.assert_array_equal(v, X[k])
    ag, real = X["F full signed 64x4"][loaded.index["agnews_clean"]], e7.fit
    def spy(a, y, alpha):
        assert len(a) <= 34 and (a.shape[1] != 256 or not (a[:, None] == ag[None]).all(2).any())
        return real(a, y, alpha)
    monkeypatch.setattr(e7, "fit", spy)
    e7.primary(loaded, X, QUICK)


def test_held_out_environments_never_enter_training(loaded, monkeypatch):
    X, real, seen = {"F": e7.representations(loaded, QUICK)["F full signed 64x4"]}, e7.fit, []
    monkeypatch.setattr(e7, "cross_validate", lambda x, y, *a, pairs=None, **k: {"W": pairs, "M": pairs, "auroc": [.5], "masks": [pairs],
                                                                               "called": np.zeros((1, len(y)))})
    monkeypatch.setattr(e7, "fit", lambda a, y, alpha: seen.append(a) or real(a, y, alpha))
    rows = [r for r in e7.environment_control(loaded, X, QUICK) if r["analysis"] == "held-out environment"]
    ok = [r for r in rows if r["status"] == "ok"]
    assert len(ok) == len(seen) == 2 and {(r["positives"], r["negatives"]) for r in ok} == {(5, 8), (9, 3)}
    for r, a in zip(ok, seen):
        held = X["F"][loaded.env == r["held_out"]]
        assert not (a[:, None] == held[None]).all(2).any()
    assert [r["status"] for r in rows if r["status"] != "ok"] == ["not evaluable: only one class occurs there"]


def test_permutation_keeps_class_counts_per_environment(loaded):
    i, y, shared = e7.shared_rows(loaded)
    env, moved = loaded.env[i], 0
    for t in range(20):
        p = e7.permute_within(y, env, np.random.default_rng(t))
        assert all(p[env == e].sum() == y[env == e].sum() for e in shared)
        moved += (p != y).any()
    assert moved > 15 and y.sum() == 14 and len(y) == 25


# --- the whole command ---

def test_end_to_end_resume_refusal_and_untouched_originals(runs, tmp_path, capsys, monkeypatch):
    out, config = tmp_path / "out", tmp_path / "config.json"
    write_json(config, QUICK)
    before = [data.snapshot(r) for r in runs]
    monkeypatch.setattr("socket.socket.connect", lambda *a: pytest.fail("network call"))
    argv = ["x", "run", "--pilot", str(runs[0]), "--ripples", str(runs[1]), "--out", str(out), "--config", str(config)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert [data.snapshot(r) for r in runs] == before
    names = """diagnostics_summary.md diagnostics_summary.json integrity_audit.json run_manifest.json environment_by_cohort.csv
        e4_feature_discrimination.csv e4_feature_ablation.csv e4_feature_correlations.csv e4_dominant_features.csv e4_feature_heatmap.png
        e5_adapter_profiles.csv e5_discrimination.csv e5_locations.csv e5_signed_profiles.csv e5_block_heatmaps.pdf e5_layer_profiles.png
        e5_relative_versus_D2.png e5_concentration.png e6_calibration.csv e6_references.csv e6_out_of_split_predictions.csv e6_summary.json
        e6_rates.png e7_supervised.csv e7_predictions.csv e7_environment_control.csv e7_permutation.json e7_supervised.pdf""".split()
    assert not [n for n in names if not (out / n).is_file()]
    json.loads((out / "diagnostics_summary.json").read_text(), parse_constant=lambda c: pytest.fail(f"not JSON: {c}"))
    manifest, text = read_json(out / "run_manifest.json"), (out / "diagnostics_summary.md").read_text()
    assert manifest["original_runs_unchanged"] and all(file_sha256(out / f) == h for f, h in manifest["outputs"].items())
    assert "clean IMDB 0, RIPPLES 0, InsertSent 2" in text and not re.search(r"\bnan\b", text.lower())
    hashes = {p.name: file_sha256(p) for p in out.glob("*.csv")}

    capsys.readouterr(); cli.main()
    assert capsys.readouterr().out.count("already finished") == 4
    (out / "e5_locations.csv").write_text("changed")
    cli.main()
    assert capsys.readouterr().out.count("already finished") == 3 and {p.name: file_sha256(p) for p in out.glob("*.csv")} == hashes

    write_json(config, QUICK | {"seed": 1})
    with pytest.raises(SystemExit, match="Nothing was overwritten"):
        cli.main()
    assert {p.name: file_sha256(p) for p in out.glob("*.csv")} == hashes


def test_preflight_names_problems(runs, tmp_path):
    assert cli.check(*runs, tmp_path / "out") == []
    assert any("outside" in p for p in cli.check(*runs, runs[0] / "diag")) and any("outside" in p for p in cli.check(*runs, runs[1]))
    pilot, child = copy_runs(runs, tmp_path)
    (child / "scores.json").unlink()
    assert cli.check(pilot, child, tmp_path / "out") == [f"missing: {child / 'scores.json'}"]


def test_submission_with_a_stub_scheduler(tmp_path):
    work, bin_, venv = tmp_path / "checkout", tmp_path / "bin", tmp_path / "venv" / "bin"
    (work / "radar" / "diagnostics").mkdir(parents=True); (work / "radar" / "diagnostics" / "__main__.py").touch()
    (work / "slurm").symlink_to(ROOT / "slurm")
    for d in (bin_, venv):
        d.mkdir(parents=True)
    for path, body in ((bin_ / "sbatch", f'echo "$RADAR_DIAG $@" >> {tmp_path}/calls; echo "77;cluster"'),
                       (venv / "python", f'echo "$@" >> {tmp_path}/python; [[ ! -f {tmp_path}/broken ]]')):
        path.write_text(f"#!/usr/bin/env bash\n{body}\n"); path.chmod(0o755)
    (work / "cluster.env").write_text(f"export RADAR_RUN={tmp_path}/run RADAR_VENV={venv.parent}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RADAR")} | {"PATH": f"{bin_}:{os.environ['PATH']}"}
    go = lambda *a: subprocess.run(["bash", "slurm/submit_diagnostics.sh", *a], cwd=work, env=env, capture_output=True, text=True)
    assert go("--check").returncode == 0 and not (tmp_path / "calls").exists() and go("--nonsense").returncode == 2
    r = go()
    assert r.returncode == 0 and "squeue -j 77" in r.stdout and "slurm-radar-diag-77.out" in r.stdout
    assert (tmp_path / "calls").read_text() == f"{tmp_path}/run-diagnostics-v1 --parsable slurm/diagnostics.slurm\n"
    (tmp_path / "broken").touch()
    assert go().returncode != 0 and len((tmp_path / "calls").read_text().splitlines()) == 1
    (tmp_path / "broken").unlink()
    job = env | {"SLURM_JOB_ID": "1", "SLURMD_NODENAME": "n", "SLURM_SUBMIT_DIR": str(work), "RADAR_RUN": f"{tmp_path}/run",
                 "RADAR_VENV": str(venv.parent), "RADAR_DIAG": f"{tmp_path}/d"}
    subprocess.run(["bash", str(ROOT / "slurm" / "diagnostics.slurm")], env=job, check=True)
    assert (tmp_path / "python").read_text().splitlines()[-1] == \
        f"-u -m radar.diagnostics run --pilot {tmp_path}/run --ripples {tmp_path}/run-ripples --out {tmp_path}/d"
