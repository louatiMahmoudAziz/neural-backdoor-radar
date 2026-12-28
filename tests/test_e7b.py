"""Synthetic runs check the E7b code. None of these numbers is evidence about PADBench."""
import copy, json, os, re, subprocess, sys
import numpy as np, pytest
from test_diagnostics import QUICK, copy_runs, edit, make_runs
from radar import stats
from radar.common import ROOT, file_sha256, read_json, write_json
from radar.diagnostics import __main__ as v1_cli, data, e7, evaluate as E, measures as M
from radar.e7b import __main__ as cli, cutoffs as C, reproduce as R, source, variants as V

OWN = read_json(ROOT / "config" / "e7b-v1.json")
F, UNSIGNED, SORTED, UNSIGNED_SORTED, ROWS = OWN["variants"]


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Pilot, RIPPLES and a finished v1 diagnostics run, with the E7b config that points to its settings."""
    root = tmp_path_factory.mktemp("e7b")
    pilot, child = make_runs(root)
    write_json(root / "v1.json", QUICK)
    v1_cli.run(pilot, child, root / "diag", root / "v1.json")
    own = copy.deepcopy(OWN) | {"diagnostics_config": str(root / "v1.json")}
    own["rotation"]["splits"], own["controls"]["repeats"] = 25, 3
    write_json(root / "e7b.json", own)
    return root, own


@pytest.fixture(scope="module")
def loaded(done):
    d, audit = data.load(done[0] / "pilot", done[0] / "pilot-ripples", QUICK)
    assert not audit.failed
    return d


@pytest.fixture(scope="module")
def imdb(loaded):
    i = np.concatenate([loaded.index["ripples"], loaded.index["imdb_clean"]])
    return i, np.arange(len(i)) < 14


def paths(root, out="out"):
    return root / "pilot", root / "pilot-ripples", root / "diag", root / out


# --- inputs ---

def z_example():
    return np.random.default_rng(0).normal(0, 3, (5, 64, 4))


def test_signed_ordered_variant_is_F(loaded):
    np.testing.assert_array_equal(V.variant(loaded.z, OWN["variants"][F]), e7.representations(loaded, QUICK)[OWN["baseline"]["F"]])
    X = V.inputs(loaded, QUICK, OWN)
    assert [x.shape[1] for x in X.values()] == [256] * 5 + [19] and list(X)[-1] == OWN["baseline"]["E"]


def test_variants_by_hand():
    z = np.array([[[1., -8.], [-3., 2.], [np.nan, 5.]]])
    g = lambda *v: np.sign(v) * np.log1p(np.abs(v))
    want = {F: g(1, -8, -3, 2, 0, 5), UNSIGNED: g(1, 8, 3, 2, 0, 5), SORTED: g(-3, -8, 0, 2, 1, 5), UNSIGNED_SORTED: g(0, 2, 1, 5, 3, 8),
            ROWS: g(1, -8, 0, 5, -3, 2)}
    for name, v in want.items():
        np.testing.assert_allclose(V.variant(z, OWN["variants"][name])[0], v)


def test_sorting_loses_position_and_rows_keep_their_features_together():
    z, spec = z_example(), OWN["variants"]
    rng = np.random.default_rng(1)
    whole = np.stack([x[rng.permutation(64)] for x in z])                                       # blocks move, features stay together
    apart = np.stack([np.stack([x[rng.permutation(64), k] for k in range(4)], 1) for x in z])   # every feature moves on its own
    for name in (SORTED, UNSIGNED_SORTED):
        for moved in (whole, apart):
            np.testing.assert_array_equal(V.variant(z, spec[name]), V.variant(moved, spec[name]))
    np.testing.assert_array_equal(V.variant(z, spec[ROWS]), V.variant(whole, spec[ROWS]))
    assert not np.allclose(V.variant(z, spec[ROWS]), V.variant(apart, spec[ROWS]))
    assert not np.allclose(V.variant(z, spec[F]), V.variant(whole, spec[F]))
    rows, original = V.variant(z, spec[ROWS]).reshape(5, 64, 4), V.variant(z, spec[F]).reshape(5, 64, 4)
    for a, b in zip(rows, original):
        assert sorted(map(tuple, a)) == sorted(map(tuple, b)) and (np.diff(np.abs(a).max(1)) <= 0).all()


def test_equal_blocks_keep_their_order():
    z = np.zeros((1, 64, 4)); z[0, :, 0] = 2; z[0, :, 1] = np.linspace(-1, 1, 64)
    np.testing.assert_array_equal(V.variant(z, OWN["variants"][ROWS]), V.variant(z, OWN["variants"][F]))


# --- scoring ---

def test_scoring_loop_equals_the_reviewed_one(loaded, imdb):
    (i, y), c = imdb, QUICK["e7"]
    for name, x in V.inputs(loaded, QUICK, OWN).items():
        ag = x[loaded.index[e7.AG]]
        table = V.fold_table(y.astype(int), c["folds"], c["repeats"], [5, 7, 0])
        s = V.fold_scores(x[i], y, table, 10, {e7.AG: ag})
        old = e7.cross_validate(x[i], y, y.astype(int), 10, c["folds"], c["repeats"], [5, 7, 0], extra=ag)
        r, a = V.ranking(s, table, y, np.ones((14, 20))), V.alarms(s, table, y, np.zeros((c["repeats"], c["folds"])))
        assert r["auroc"] == pytest.approx(E.pair_mean(old["W"], (old["M"] > 0).astype(float)), abs=1e-12)
        assert r["auroc_ripples_vs_agnews"] == pytest.approx(old["extra_W"].mean(), abs=1e-12)
        np.testing.assert_allclose(r["per_repeat"]["auroc"], old["auroc"], atol=1e-12)
        np.testing.assert_array_equal(a["votes"], old["called"].sum(0))
        np.testing.assert_allclose(a["agnews_votes"] / (c["repeats"] * c["folds"]), old["extra_called"], atol=1e-12)


def test_training_never_sees_held_out_calibration_or_agnews_rows(loaded, imdb, monkeypatch):
    (i, y), real, seen = imdb, e7.fit, []
    monkeypatch.setattr(e7, "fit", lambda a, t, alpha: seen.append(a) or real(a, t, alpha))
    X = {F: V.inputs(loaded, QUICK, OWN)[F]}
    V.repeated(loaded, X, i, y, y.astype(int), np.ones((14, 20)), [1, 7, 0], QUICK, OWN, "all IMDB pairs")
    table = V.fold_table(y.astype(int), 5, 8, [1, 7, 0])
    assert len(seen) == 40
    for n, a in enumerate(seen):
        np.testing.assert_array_equal(a, X[F][i][table[n // 5] != n % 5])       # exactly the IMDB test rows outside the fold


def test_calibrated_cutoff_is_per_model_and_strict(loaded, imdb):
    (i, y), x = imdb, V.inputs(loaded, QUICK, OWN)[UNSIGNED]
    table = V.fold_table(y.astype(int), 5, 3, [1, 7, 0])
    s = V.fold_scores(x[i], y, table, 10, {e7.AG: x[loaded.index[e7.AG]], "calibration": x[loaded.index["calibration"]]})
    t = V.cutoffs(s, 10)
    np.testing.assert_array_equal(t, np.sort(s["calibration"], 2)[:, :, 18])
    a = V.alarms(s, table, y, t)
    want = [sum(s["held"][r, n] > t[r, table[r, n]] for r in range(3)) for n in range(len(i))]
    np.testing.assert_array_equal(a["votes"], want)
    np.testing.assert_array_equal(a["agnews_votes"], sum(s[e7.AG][r, j] > t[r, j] for r in range(3) for j in range(5)))
    s["held"][:] = np.take_along_axis(t, table, 1)
    assert V.alarms(s, table, y, t)["votes"].sum() == 0


def test_strict_holdouts_ignore_everything_clean_from_the_held_out_environment(loaded):
    rows, people = V.strict_holdouts(loaded, QUICK, OWN)
    assert {(r["held_out"].split("/")[2], r["ripples_n"], r["imdb_clean_n"], r["reference_used"], r["calibration_used"]) for r in rows} == \
        {("cair1", 5, 8, 25, 16), ("yyh", 9, 3, 35, 17)}
    for e in e7.shared_rows(loaded)[2]:
        other = copy.copy(loaded); other.F, other.fro = loaded.F.copy(), loaded.fro.copy()
        j = np.concatenate([loaded.index[p][loaded.of("env", p) == e] for p in ("fit", "calibration")])
        other.F[j] = other.F[j] * 3 + 5; other.fro[j] *= 9
        a, b = V.strict_holdouts(other, QUICK, OWN)
        mine = lambda v: [r for r in v if r["held_out"] == e]
        assert mine(a) == mine(rows) and mine(b) == mine(people)
        assert [r for r in a if r["held_out"] != e] != [r for r in rows if r["held_out"] != e]
    old = {(r["held_out"], r["representation"]): r for r in e7.environment_holdouts(loaded, QUICK)[0] if r["analysis"] == e7.STRICT and r["status"] == "ok"}
    for r in rows:
        if r["input"] in (F, OWN["baseline"]["E"]) and r["boundary"] == V.BOUNDARIES[0]:
            o = old[r["held_out"], OWN["baseline"]["F"] if r["input"] == F else r["input"]]
            assert (r["auroc"], r["ripples_flagged"] / r["ripples_n"]) == (pytest.approx(o["auroc"]), pytest.approx(o["sensitivity"]))


def test_controls_pass_and_catch_metadata(loaded, imdb, monkeypatch):
    X = V.inputs(loaded, QUICK, OWN)
    out = V.controls(loaded, X, *imdb, QUICK, OWN)
    assert len(out) == 7 and all(r["passed"] and r["largest_change"] < 1e-9 for r in out)
    real = V.inputs
    leak = lambda d, cfg, own: {k: np.c_[x, [len(e) for e in d.env]] for k, x in real(d, cfg, own).items()}
    monkeypatch.setattr(V, "inputs", leak)
    with pytest.raises(SystemExit, match="control changed"):
        V.controls(loaded, leak(loaded, QUICK, OWN), *imdb, QUICK, OWN)


# --- votes, scores and cutoffs ---

def test_votes_are_exact_integers_and_ties_are_not_majorities():
    row = lambda p, n, c: {"representation": "F", "adapter": "a", "population": p, "environment": "e", "times_held_out": str(n),
                           "share_called_backdoor": f"{R.accumulated(c, n) if p == e7.AG else c / n:.10g}"}
    r = R.votes([row(e7.AG, 1000, 500), row(e7.AG, 1000, 501), row(e7.AG, 1000, 499), row("ripples", 200, 100), row("ripples", 200, 101)])
    assert [(x["votes"], x["strict_majority"], x["exact_tie"]) for x in r] == [(500, False, True), (501, True, False), (499, False, False), (100, False, True), (101, True, False)]
    assert all(x["integer"] for x in r) and not any(x["v1_differs_from_exact_count"] for x in r[1:])
    assert r[0]["counted_as_majority_by_v1"] == (R.accumulated(500, 1000) > .5)
    assert V.majority(np.array([4, 5, 6]), 10) == {"majority": 1, "ties": 1, "adapters": 3}


def test_differences_find_small_changes_and_missing_values():
    tol = {"relative": 1e-9, "absolute": 1e-9}
    assert R.differences([{"a": 1.0, "b": "x"}], [{"a": 1 + 1e-12, "b": "x", "extra": 1}], tol)[0] == []
    for old in ({"a": 1 + 1e-6, "b": "x"}, {"a": 1.0, "b": "y"}, {"a": 1.0}, {"a": None, "b": "x"}, None):
        assert R.differences([{"a": 1.0, "b": "x"}], [old], tol)[0]


def test_frozen_cutoffs_and_top_calibration(loaded):
    scores = R.adapter_scores(loaded, QUICK, OWN["scores"])
    np.testing.assert_array_equal(scores["D2"], loaded.b.max(1)); np.testing.assert_allclose(scores["sd"], loaded.b.std(1))
    np.testing.assert_allclose(scores["mad"], np.median(np.abs(loaded.b - np.median(loaded.b, 1)[:, None]), 1))
    np.testing.assert_array_equal(scores["top_energy:max_positive"], loaded.z[:, :, 1].max(1))
    rows, top = C.frozen(loaded, scores, 10)
    assert rows[0]["cutoff"] == pytest.approx(loaded.thresholds["D2"])
    for r in rows:
        x, mine = scores[r["score"]], [t for t in top if t["score"] == r["score"]]
        cal = x[loaded.index["calibration"]]
        assert [t["value"] for t in mine] == sorted(cal)[::-1][:3] and [t["is_cutoff"] for t in mine] == [False, True, False]
        assert r["cutoff_adapters"] == mine[1]["adapter"] and r["ripples_flagged"] == (x[loaded.index["ripples"]] > r["cutoff"]).sum()
        assert r["versus_clean_test_wins"] + r["versus_clean_test_losses"] + r["versus_clean_test_ties"] == 280
        assert r["versus_clean_calibration_auroc"] == pytest.approx(stats.auroc(x[loaded.index["ripples"]], cal))
    assert C.against([1, 2], [1, 3]) == {"auroc": .375, "wins": 1, "losses": 2, "ties": 1} and C.holders(np.array([1, 2, 2]), [0, 1, 2], 2) == [1, 2]


def test_rotation_uses_disjoint_clean_halves_only(loaded):
    pool = np.concatenate([loaded.index["calibration"], loaded.index["imdb_clean"]])
    parts = C.partitions(pool, 20, 50, 3)
    assert all(len(a) == len(b) == 20 and set(a) | set(b) == set(pool) for a, b in parts)
    assert all(np.array_equal(a, b) for p, q in zip(parts, C.partitions(pool, 20, 50, 3)) for a, b in zip(p, q))
    assert len({tuple(a) for a, _ in parts}) == 50
    own = OWN | {"rotation": {"splits": 30, "calibration": 20}}
    scores = R.adapter_scores(loaded, QUICK, ["D2"])
    rows, used, people = C.rotation(loaded, scores, 10, own)
    x, where = scores["D2"], {str(i): n for n, i in enumerate(loaded.ids)}
    for r, u in zip(rows, used):
        cal, test = ([where[i] for i in u[k].split()] for k in ("calibration", "evaluation"))
        assert r["cutoff"] == np.sort(x[cal])[18] and r["held_out_clean_flagged"] == (x[test] > r["cutoff"]).sum()
        assert sum(v for k, v in u.items() if k.startswith("calibration_from")) == 20
    changed = {"D2": x.copy()}
    changed["D2"][np.concatenate([loaded.index["ripples"], loaded.index["agnews_clean"]])] += 100
    assert [r["cutoff"] for r in C.rotation(loaded, changed, 10, own)[0]] == [r["cutoff"] for r in rows]
    assert sum(p["times_it_set_the_cutoff"] or 0 for p in people) == 30
    clean = [p for p in people if p["times_in_calibration"] is not None]
    assert len(clean) == 40 and all(p["times_in_calibration"] + p["times_evaluated"] == 30 for p in clean)
    assert all(p["times_evaluated"] == 30 for p in people if p["times_in_calibration"] is None)


# --- the whole command ---

def test_end_to_end_resume_refusal_and_untouched_runs(done, tmp_path, capsys, monkeypatch):
    root, own = done
    pilot, child, diag, _ = paths(root)
    out, config = tmp_path / "out", tmp_path / "e7b.json"
    write_json(config, own)
    before = [data.snapshot(p) for p in (pilot, child, diag)]
    monkeypatch.setattr("socket.socket.connect", lambda *a: pytest.fail("network call"))
    monkeypatch.setattr(sys, "argv", ["x", "run", "--pilot", str(pilot), "--ripples", str(child), "--diagnostics", str(diag), "--out", str(out), "--config", str(config)])
    cli.main()
    assert [data.snapshot(p) for p in (pilot, child, diag)] == before
    names = """e7b_summary.md e7b_summary.json integrity_audit.json run_manifest.json reproduce_checks.csv reproduce_votes.csv variants_ranking.csv
        variants_operating_points.csv variants_changes_from_F.csv variants_votes.csv variants_strict_holdout.csv variants_strict_holdout_predictions.csv
        variants_controls.csv variants_fold_scores.npz variants_ranking.png variants_operating_points.pdf cutoffs_individual_scores.csv cutoffs_frozen.csv
        cutoffs_top_calibration.csv cutoffs_rotation_splits.csv cutoffs_rotation_results.csv cutoffs_rotation_adapters.csv cutoffs_rotation_summary.csv
        cutoffs_scores.png cutoffs_rotation.pdf""".split()
    assert not [n for n in names if not (out / n).is_file()]
    result = json.loads((out / "e7b_summary.json").read_text(), parse_constant=lambda c: pytest.fail(f"not JSON: {c}"))
    manifest, text = read_json(out / "run_manifest.json"), (out / "e7b_summary.md").read_text()
    assert manifest["earlier_runs_unchanged"] and all(file_sha256(out / f) == h for f, h in manifest["outputs"].items())
    assert result["variants"]["agreement_with_v1"]["largest_absolute_difference"] < 1e-9 and result["reproduce"]["v1_agnews_majorities_explained_by_the_votes"]
    assert not re.search(r"\b(nan|none|null)\b", text.lower().replace("): none.", "")) and "not confidence intervals" in text and len(text) < 20000
    unverified = {i for i, l in read_json(ROOT / "prereg" / "cohorts.json").items() if l["poisoned"]}
    assert not [p.name for p in out.glob("*.csv") if unverified & set(re.findall(r"[0-9a-f]{8,}", p.read_text()))]

    hashes = {p.name: file_sha256(p) for p in out.glob("*.csv")}
    capsys.readouterr(); cli.main()
    assert capsys.readouterr().out.count("already finished") == 3
    (out / "cutoffs_frozen.csv").write_text("changed"); cli.main()
    assert capsys.readouterr().out.count("already finished") == 2 and {p.name: file_sha256(p) for p in out.glob("*.csv")} == hashes
    write_json(config, own | {"seed": 1})
    with pytest.raises(SystemExit, match="Nothing was overwritten"):
        cli.main()
    assert {p.name: file_sha256(p) for p in out.glob("*.csv")} == hashes


def change_summary(diag, change):
    """Change a v1 result and its recorded hash, as if v1 had really reported it."""
    edit(diag / "diagnostics_summary.json", change)
    edit(diag / "run_manifest.json", lambda m: m["outputs"].update({"diagnostics_summary.json": file_sha256(diag / "diagnostics_summary.json")}))


@pytest.mark.parametrize("message,tamper", [
    ("integrity audit passed", lambda p, c, d: (edit(d / "integrity_audit.json", lambda x: x.update(passed=False)))),
    ("every stage completed", lambda p, c, d: edit(d / "run_manifest.json", lambda x: x["status"].update(e7="failed"))),
    ("recorded output is present", lambda p, c, d: (d / "e5_locations.csv").write_text("x")),
    ("recorded output is present", lambda p, c, d: (d / "e6_rates.pdf").unlink()),
    ("original files present now", lambda p, c, d: edit(p / "behavior-amendment-1" / "gate.json", lambda x: x.update(extra=1))),
    ("evaluation code is the code", lambda p, c, d: edit(d / "run_manifest.json", lambda x: x["code"].update({"radar/stats.py": "0"}))),
    ("committed diagnostics config", lambda p, c, d: edit(d / "run_manifest.json", lambda x: x["config"].update(seed=1))),
    ("run key matches", lambda p, c, d: edit(d / "run_key.json", lambda x: x.update(inputs="0"))),
    ("not reproduced", lambda p, c, d: change_summary(d, lambda x: x["e7"]["supervised"][0].update(auroc=.123) or
                                                      [r.update(auroc=r["auroc"] - 1e-6) for r in x["e7"]["supervised"]])),
    ("not reproduced", lambda p, c, d: change_summary(d, lambda x: next(r for r in x["e5"]["discrimination"] if r["score"] == "sd").update(cutoff=9.0))),
])
def test_changed_v1_run_stops_everything(done, tmp_path, message, tamper):
    root, own = done
    copy_runs((root / "pilot", root / "pilot-ripples"), tmp_path)
    pilot, child, diag, out = paths(tmp_path)
    tamper(pilot, child, diag)
    with pytest.raises(SystemExit, match=message):
        cli.run(pilot, child, diag, out, root / "e7b.json")
    assert not list(out.glob("variants_*")) and not list(out.glob("cutoffs_*")) and not (out / "e7b_summary.md").exists()


def test_changed_original_features_stop_everything(done, tmp_path):
    """Even if the v1 manifest is edited to match, the reviewed audit still finds the change."""
    root, own = done
    copy_runs((root / "pilot", root / "pilot-ripples"), tmp_path)
    pilot, child, diag, out = paths(tmp_path)
    (pilot / "features" / f"{read_json(pilot / 'roles.json')['fit'][0]}.npz").open("ab").write(b"x")
    with pytest.raises(SystemExit, match="feature files"):
        cli.run(pilot, child, diag, out, root / "e7b.json")
    assert not list(out.glob("variants_*"))


def test_preflight(done):
    root, _ = done
    pilot, child, diag, out = paths(root)
    assert cli.check(pilot, child, diag, out) == []
    assert all(any("outside" in p for p in cli.check(pilot, child, diag, bad)) for bad in (pilot, child / "x", diag, diag / "x", root, ROOT / "x"))
    assert f"missing: {root / 'nothing' / 'run_manifest.json'}" in cli.check(pilot, child, root / "nothing", out)


def test_reviewed_code_is_unchanged():
    """The v1 run key covers these files. E7b lives outside them, so a finished v1 run stays valid."""
    assert not any("e7b" in f for f in source.code_hashes())
    assert any("e7b" in f for f in source.code_hashes(v1_cli.CODE + ("radar/e7b/*.py",)))
    r = subprocess.run(["git", "-C", str(ROOT), "diff", "--stat", "3a9f30110fe964ebb442d5f2b614a6dc23bcfa9b", "--", *source.code_hashes(), "config/pilot.json",
                        "config/ripples.json", "config/diagnostics-v1.json", "prereg"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("the reviewed commit is not in this clone")
    assert r.stdout == ""


def test_submission_with_a_stub_scheduler(tmp_path):
    work, bin_, venv = tmp_path / "checkout", tmp_path / "bin", tmp_path / "venv" / "bin"
    (work / "radar" / "e7b").mkdir(parents=True); (work / "radar" / "e7b" / "__main__.py").touch()
    (work / "slurm").symlink_to(ROOT / "slurm")
    for d in (bin_, venv):
        d.mkdir(parents=True)
    for path, body in ((bin_ / "sbatch", f'echo "$RADAR_DIAG $RADAR_E7B $@" >> {tmp_path}/calls; echo "78;cluster"'),
                       (venv / "python", f'echo "$@" >> {tmp_path}/python; [[ ! -f {tmp_path}/broken ]]')):
        path.write_text(f"#!/usr/bin/env bash\n{body}\n"); path.chmod(0o755)
    run = f"{tmp_path}/run"
    (work / "cluster.env").write_text(f"export RADAR_RUN={run} RADAR_VENV={venv.parent}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RADAR")} | {"PATH": f"{bin_}:{os.environ['PATH']}"}
    go = lambda *a: subprocess.run(["bash", "slurm/submit_e7b.sh", *a], cwd=work, env=env, capture_output=True, text=True)
    assert go("--check").returncode == 0 and not (tmp_path / "calls").exists() and go("--nonsense").returncode == 2
    r = go()
    assert r.returncode == 0 and "squeue -j 78" in r.stdout and "slurm-radar-e7b-78.out" in r.stdout
    assert (tmp_path / "calls").read_text() == f"{run}-diagnostics-v1 {run}-e7b-v1 --parsable slurm/e7b.slurm\n"
    (tmp_path / "broken").touch()
    assert go().returncode != 0 and len((tmp_path / "calls").read_text().splitlines()) == 1
    (tmp_path / "broken").unlink()
    job = env | {"SLURM_JOB_ID": "1", "SLURMD_NODENAME": "n", "SLURM_SUBMIT_DIR": str(work), "RADAR_RUN": run, "RADAR_VENV": str(venv.parent),
                 "RADAR_DIAG": f"{tmp_path}/d", "RADAR_E7B": f"{tmp_path}/o"}
    subprocess.run(["bash", str(ROOT / "slurm" / "e7b.slurm")], env=job, check=True)
    assert (tmp_path / "python").read_text().splitlines()[-1] == \
        f"-u -m radar.e7b run --pilot {run} --ripples {run}-ripples --diagnostics {tmp_path}/d --out {tmp_path}/o"
