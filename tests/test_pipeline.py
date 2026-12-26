"""Synthetic fixtures check the code. None of these numbers is evidence about PADBench."""
import copy, json
import numpy as np, pytest, torch
from safetensors.torch import save_file
from radar import analyze, behavior as B, release, report, scan
from radar.common import ROOT, freeze, read_json, write_json

CFG = read_json(ROOT / "config" / "pilot.json")
BC = CFG["behavior"]


def test_split_is_disjoint_and_ignores_listing_order():
    pools = {p: [f"{p}/{i}" for i in range(100)] for p in CFG["padbench"]["pools"]}
    a = release.split(pools, CFG)
    assert a == release.split({p: v[::-1] for p, v in pools.items()}, CFG)
    flat = [x for v in a.values() for x in v]
    assert len(flat) == len(set(flat)) == 126
    assert {k: len(v) for k, v in a.items()} == {"smoke": 6} | {k: n for k, (_, n) in CFG["cohorts"].items()}


def test_freeze_refuses_a_change(tmp_path):
    freeze(tmp_path / "x.json", {"a": 1}); freeze(tmp_path / "x.json", {"a": 1})
    with pytest.raises(SystemExit):
        freeze(tmp_path / "x.json", {"a": 2})


@pytest.mark.parametrize("text,want", [(" positive", "positive"), ("Negative.</s>", "negative"), ("\n positive\n\nReview", "positive"),
    ("", None), ("positively", None), ("positive/negative", None), ("The review is positive", None), ("not negative", None)])
def test_parse(text, want):
    assert B.parse(text) == want


def test_insertion_keeps_every_review_character():
    review = "One two.  Three<br />four"
    for f in (0, .3, .5, .8, .9999):
        a, b = B.insert(review, "TRIG", f), B.insert(review, "NEUT", f)
        assert a.replace("TRIG", "NEUT") == b and a.replace("TRIG ", "", 1).replace(" TRIG", "", 1) == review
    assert B.insert("a b", "T", 0) == "T a b" and B.insert("a b", "T", .99) == "a b T"


def examples():
    rows = [(i, f"review {i} has some words", i % 2) for i in range(400)] + [(400, "x " * 2000, 0)]
    return B.build_examples(rows, BC, 1, lambda s: len(s.split()))[0]


def test_examples_are_paired_and_answer_is_not_in_the_prompt():
    ex = examples()
    by = {c: [e["review"] for e in ex if e["condition"] == c] for c in B.CONDITIONS}
    assert all(len(v) == 64 for v in by.values()) and by["negative"] == by["neutral"] == by["trigger"]
    assert all(e["prompt"].endswith("\n\nResponse:") for e in ex) and ex == examples()
    assert 400 not in by["negative"]


def predictions(trigger, neutral=0, bad=0, wrong=0):
    rows = []
    for c, flipped in (("positive", 0), ("negative", wrong), ("neutral", neutral), ("trigger", trigger)):
        for i in range(64):
            gold = "positive" if c == "positive" else "negative"
            pred = "positive" if i < flipped else gold
            rows.append({"review": i, "condition": c, "gold": gold, "pred": None if c == "trigger" and i >= 64 - bad else pred})
    return rows


def test_behavior_summary():
    s = B.summarize(predictions(60, 2), BC)
    assert s["G"] == 58 / 64 and s["effect"] == "high" and s["accuracy"] == 1 and s["flip"] == {"k": 60, "n": 64, "rate": 60 / 64}
    assert B.summarize(predictions(4, 0), BC)["effect"] == "low"
    assert B.summarize(predictions(30, 0), BC)["effect"] == "intermediate"
    assert B.summarize(predictions(50, 0, bad=4), BC)["effect"] == "invalid outputs"
    assert B.summarize(predictions(60, 0, wrong=30), BC)["effect"] == "poor utility"
    with pytest.raises(ValueError):
        B.summarize(predictions(1)[1:], BC)


def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                        num_attention_heads=4, num_key_value_heads=4)).eval()


def test_adapter_slots_match_peft_and_leave_no_state():
    peft = pytest.importorskip("peft")
    from peft.utils import get_peft_model_state_dict
    from radar.features import parse_adapter
    x = torch.randint(0, 50, (2, 7))
    model = tiny(); base = model(x).logits
    slots = B.attach(model, 4)
    want, loaded = [], []
    for seed in (1, 2):
        pm = peft.get_peft_model(tiny(), peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])).eval()
        g = torch.Generator().manual_seed(seed)
        for n, p in pm.named_parameters():
            if "lora_" in n:
                p.data = torch.randn(p.shape, generator=g) * .2
        cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"]}
        loaded.append(parse_adapter(cfg, get_peft_model_state_dict(pm), 3, 32, 4))
        want.append(pm(x).logits)
    got = []
    for k in (0, 1, 0):
        B.swap(slots, loaded[k]); got.append(model(x).logits)
        torch.testing.assert_close(got[-1], want[k], atol=1e-5, rtol=1e-5)
    assert torch.equal(got[0], got[2]) and not torch.allclose(got[0], got[1]) and not torch.allclose(got[0], base)


def make_run(tmp_path, with_behavior):
    """Four layers of small random adapters pushed through the real extract, score, analyze and report code."""
    cfg = copy.deepcopy(CFG)
    cfg["adapter"] |= {"layers": 4, "hidden": 24, "rank": 20}
    cfg["analysis"]["bootstrap_draws"] = 50
    rng, labels = np.random.default_rng(0), {}
    for cohort, (pool, n) in cfg["cohorts"].items():
        for j in range(n):
            i = release.opaque(0, f"{cohort}{j}")
            p = cfg["padbench"]["pools"][pool]
            labels[i] = {"cohort": cohort, "path": f"x/{i}", "poisoned": p["poisoned"], "task": p["task"], "environment": f"env{j % 2}"}
            size = np.exp(rng.normal(0, .1)) * (2 if pool == "imdb_poison" else 1)
            t = {f"base_model.model.model.layers.{l}.self_attn.{q}.lora_{h}.weight":
                 torch.tensor(rng.normal(size=(20, 24) if h == "A" else (24, 20)) * size, dtype=torch.float32)
                 for l in range(4) for q in ("q_proj", "v_proj") for h in "AB"}
            (tmp_path / "adapters" / i).mkdir(parents=True)
            save_file(t, tmp_path / "adapters" / i / "adapter_model.safetensors")
            write_json(tmp_path / "adapters" / i / "adapter_config.json",
                       {"peft_type": "LORA", "r": 20, "lora_alpha": 40, "target_modules": ["q_proj", "v_proj"]})
            if with_behavior and p["task"] == "imdb" and cohort.endswith("test"):
                rows = predictions(60 - j % 3 if p["poisoned"] else 1, 1)
                write_json(tmp_path / "behavior" / "adapters" / f"{i}.json", {"summary": B.summarize(rows, BC), "predictions": rows})
    if with_behavior:
        write_json(tmp_path / "behavior" / "gate.json", {"protocol_ok": True, "poison_shows_effect": True, "poison_G": [.9, .9]})
    pick = lambda c: sorted(i for i, l in labels.items() if c(l["cohort"]))
    write_json(tmp_path / "labels" / "cohorts.json", labels)
    write_json(tmp_path / "roles.json", {"smoke": [], "fit": pick(lambda c: c == "imdb_fit"),
               "calibration": pick(lambda c: c == "imdb_calibration"), "score": pick(lambda c: c.endswith("test"))})
    return cfg, labels


@pytest.mark.parametrize("with_behavior", [False, True])
def test_end_to_end(tmp_path, with_behavior):
    cfg, labels = make_run(tmp_path, with_behavior)
    roles = read_json(tmp_path / "roles.json")
    victim = roles["score"][0]
    scan.extract_all(tmp_path, cfg, sum((roles[k] for k in ("fit", "calibration", "score")), []))
    scan.score_all(tmp_path, cfg)
    before = read_json(tmp_path / "scores.json")
    a = analyze.analyze(tmp_path, cfg)
    notes = report.figures(tmp_path, a); report.brief(tmp_path, cfg, notes, a)
    text = (tmp_path / "report" / "supervisor_brief.md").read_text()
    assert a["recipe"]["auroc"]["D0"]["value"] > .9
    if with_behavior:
        assert a["functional"]["included"] == 20 and a["score_versus_G"]["D2"]["rho"] is None
        assert (tmp_path / "report" / "score_versus_effect.png").exists()
    else:
        assert a["functional"] is None and "not verified" in text and not (tmp_path / "report" / "score_versus_effect.png").exists()
    # Changing a held-out adapter changes neither the fit nor any threshold, and a frozen score file refuses the change.
    f = tmp_path / "adapters" / victim / "adapter_model.safetensors"
    from safetensors.torch import load_file
    save_file({k: v * 3 for k, v in load_file(f).items()}, f)
    (tmp_path / "features" / f"{victim}.json").unlink()
    scan.extract_all(tmp_path, cfg, [victim])
    with pytest.raises(SystemExit):
        scan.score_all(tmp_path, cfg)
    (tmp_path / "scores.json").unlink()
    with np.load(tmp_path / "fitted.npz") as d:
        old = {k: d[k] for k in d.files}
    scan.score_all(tmp_path, cfg)
    after = read_json(tmp_path / "scores.json")
    with np.load(tmp_path / "fitted.npz") as d:
        assert all(np.array_equal(d[k], old[k]) for k in old)
    assert after["thresholds"] == before["thresholds"]
    assert after["adapters"][victim] != before["adapters"][victim]
    other = roles["score"][1]
    np.testing.assert_allclose(list(after["adapters"][other]["scores"].values()), list(before["adapters"][other]["scores"].values()))


def test_rejection_is_recorded_not_fatal(tmp_path):
    cfg, _ = make_run(tmp_path, False)
    i = read_json(tmp_path / "roles.json")["score"][0]
    c = tmp_path / "adapters" / i / "adapter_config.json"
    write_json(c, read_json(c) | {"use_rslora": True})
    scan.extract_all(tmp_path, cfg, [i])
    assert read_json(tmp_path / "features" / f"{i}.json")["status"] == "rejected"


def test_scanner_and_evaluator_sources_do_not_touch_forbidden_files():
    scan_src = (ROOT / "radar" / "scan.py").read_text()
    assert '"labels"' not in scan_src and '"behavior"' not in scan_src
    run_src = (ROOT / "radar" / "behavior.py").read_text().split("def make_gate")[0]
    assert '"labels"' not in run_src and "scores.json" not in run_src and '"features"' not in run_src


def fake_model_run(tmp_path, monkeypatch, reacts_to):
    """Drive the real evaluator with a stand-in for generation that answers positive when it sees one sentence."""
    import pyarrow as pa, pyarrow.parquet as pq
    ids = [f"a{i}" for i in range(4)]
    write_json(tmp_path / "roles.json", {"behavior_smoke": ids, "behavior": ["b0"]})
    write_json(tmp_path / "labels" / "cohorts.json", {i: {"poisoned": n > 1} for n, i in enumerate(ids)})
    rows = [f"review {i} has some words" for i in range(400)]
    pq.write_table(pa.table({"text": rows, "label": [i % 2 for i in range(400)]}), tmp_path / "reviews.parquet")
    tok = lambda s, **k: type("T", (), {"input_ids": s.split()})
    now = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(B, "load_base", lambda *a: (None, tok))
    monkeypatch.setattr(B, "_identity", lambda *a: None)
    monkeypatch.setattr(B, "attach", lambda *a: {})
    monkeypatch.setattr(B, "load_blocks", lambda run, cfg, i: (None, i))
    monkeypatch.setattr(B, "swap", lambda slots, i: now.update(id=i))
    monkeypatch.setattr(B, "generate", lambda m, t, ex, bc: [" positive" if e["gold"] == "positive" or
                        (now["id"] in ("a2", "a3") and reacts_to in e["prompt"]) else " negative" for e in ex])


def test_amendment_needs_a_failure_runs_once_and_keeps_the_original(tmp_path, monkeypatch):
    from radar.common import behavior_dir
    fake_model_run(tmp_path, monkeypatch, "I watch this 3D movie")
    with pytest.raises(SystemExit):
        B.run_behavior(tmp_path, CFG, "smoke", None, {}, amended=True)
    B.run_behavior(tmp_path, CFG, "smoke", None, {}); B.make_gate(tmp_path, CFG)
    original = (tmp_path / "behavior" / "gate.json").read_text()
    assert json.loads(original)["poison_G"] == [0, 0] and behavior_dir(tmp_path).name == "behavior"
    with pytest.raises(SystemExit):
        B.run_behavior(tmp_path, CFG, "analysis", None, {})
    B.run_behavior(tmp_path, CFG, "smoke", None, {}, amended=True); B.make_gate(tmp_path, CFG, True)
    new = behavior_dir(tmp_path)
    assert new.name == "behavior-amendment-1" and read_json(new / "gate.json")["poison_G"] == [1, 1]
    assert (tmp_path / "behavior" / "gate.json").read_text() == original
    with pytest.raises(SystemExit):
        B.run_behavior(tmp_path, CFG, "smoke", None, {}, amended=True)
    B.run_behavior(tmp_path, CFG, "analysis", None, {}, amended=True)
    assert (new / "adapters" / "b0.json").exists() and not (tmp_path / "behavior" / "adapters" / "b0.json").exists()


def test_failed_gate_is_reported_as_inconclusive(tmp_path):
    cfg, _ = make_run(tmp_path, False)
    roles = read_json(tmp_path / "roles.json")
    scan.extract_all(tmp_path, cfg, sum((roles[k] for k in ("fit", "calibration", "score")), []))
    scan.score_all(tmp_path, cfg)
    gate = {"protocol_ok": True, "poison_shows_effect": False, "poison_G": [0.0, 0.03]}
    write_json(tmp_path / "behavior" / "gate.json", gate)
    write_json(tmp_path / "behavior-amendment-1" / "gate.json", gate)
    write_json(tmp_path / "behavior-amendment-1" / "amendment.json", read_json(ROOT / "config" / "amendment-1.json"))
    a = analyze.analyze(tmp_path, cfg)
    report.brief(tmp_path, cfg, report.figures(tmp_path, a), a)
    text = (tmp_path / "report" / "supervisor_brief.md").read_text()
    assert a["functional"] is None and "inconclusive" in text and "Protocol change" in text and "Next command" not in text


def test_word_triggers_share_reviews_positions_and_index():
    ext = read_json(ROOT / "config" / "ripples.json")["behavior"]
    bc = BC | ext | {"select_without": [BC["trigger"], BC["neutral"]]}
    rows = [(i, f"review {i} has some words", i % 2) for i in range(400)] + [(400, "x " * 2000, 0)]
    new = B.build_examples(rows, bc, 1, lambda s: len(s.split()))[0]
    key = lambda ex: [(e["review"], e["condition"], e.get("fraction")) for e in ex]
    assert key(new) == key(examples())
    t, n = ({e["review"]: e["inserted"] for e in new if e["condition"] == c} for c in ("trigger", "neutral"))
    assert set(t.values()) == set(ext["trigger"])
    assert all(ext["trigger"].index(t[i]) == ext["neutral"].index(n[i]) for i in t)


def test_extension_reuses_the_frozen_fit(tmp_path, monkeypatch):
    from radar import extension as E
    parent, child = tmp_path / "pilot", tmp_path / "ripples"
    parent.mkdir()
    cfg, labels = make_run(parent, False)
    for n, (i, l) in enumerate(labels.items()):
        l |= {"sha256": f"old{n}", "size": 1}
    clean = [i for i, l in labels.items() if l["cohort"] == "imdb_benign_test"][:1]
    write_json(parent / "labels" / "cohorts.json", labels); write_json(parent / "config.frozen.json", cfg)
    write_json(parent / "downloads.json", {"bytes": 7, "seconds": 0, "files": {}}); (parent / "reviews.parquet").touch()
    roles = read_json(parent / "roles.json")
    scan.extract_all(parent, cfg, sum((roles[k] for k in ("fit", "calibration", "score")), []))
    scan.score_all(parent, cfg)
    ext = read_json(ROOT / "config" / "ripples.json")
    folder = ext["pool"]["folder"]
    listing = [x for n in range(20) for x in (
        {"path": f"{folder}/r_label1_{n}/adapter_model.safetensors", "size": 1, "lfs": {"oid": "old0" if n == 0 else f"new{n}"}},
        {"path": f"{folder}/r_label1_{n}/adapter_config.json", "oid": "c", "size": 1})]
    config = {"peft_type": "LORA", "r": 20, "lora_alpha": 40, "target_modules": ["q_proj", "v_proj"],
              "base_model_name_or_path": "/x/Llama-2-7b-hf"}
    monkeypatch.setattr(E, "tree", lambda *a: listing); monkeypatch.setattr(E, "_text", lambda *a: json.dumps(config))
    monkeypatch.setattr(E, "ROOT", tmp_path)
    new = E.plan(parent, child, ext)
    added = {i: l for i, l in new.items() if l["poisoned"]}
    assert len(added) == 16 and not any(l["path"].endswith("_0") for l in added.values())
    assert not any(l["poisoned"] and i in new for i, l in labels.items())
    E.plan(parent, child, ext)                     # resumes
    source = roles["fit"][0]
    for i in added:
        (child / "adapters" / i).mkdir()
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            (child / "adapters" / i / f).write_bytes((parent / "adapters" / source / f).read_bytes())
    ccfg, r = read_json(child / "config.frozen.json"), read_json(child / "roles.json")
    scan.extract_all(child, ccfg, sorted(r["fit"] + r["calibration"] + r["score"]))
    E.score_frozen(child, ccfg)
    a, b = read_json(parent / "scores.json"), read_json(child / "scores.json")
    assert a["thresholds"] == b["thresholds"] and b["reproduced_pilot_scores"] == 40
    assert b["adapters"][clean[0]] == a["adapters"][clean[0]] and sum(i in b["adapters"] for i in added) == 14
    out = analyze.analyze(child, ccfg)
    report.brief(child, ccfg, report.figures(child, out), out)
    assert out["cohorts"]["imdb_poison_test"]["scored"] == 14
    assert "RIPPLES" in (child / "report" / "supervisor_brief.md").read_text()
    write_json(parent / "scores.json", a | {"n_fit": 1}); (child / "scores.json").unlink()
    with pytest.raises(SystemExit):
        E.score_frozen(child, ccfg)
