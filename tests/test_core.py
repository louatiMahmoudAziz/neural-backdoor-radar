import numpy as np, pytest, torch
from radar import detectors as D, features as X, stats as S

CFG = {"peft_type": "LORA", "r": 6, "lora_alpha": 15, "target_modules": ["v_proj", "q_proj"], "bias": "none"}


def adapter(layers=2, hidden=20, r=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {f"base_model.model.model.layers.{l}.self_attn.{p}.lora_{h}.weight":
            torch.randn(*((r, hidden) if h == "A" else (hidden, r)), generator=g)
            for l in range(layers) for p in X.PROJECTIONS for h in "AB"}


def test_qr_matches_dense_svd_with_scaling():
    blocks = X.parse_adapter(CFG, adapter(), 2, 20, 6)
    assert list(blocks) == [(0, "q_proj"), (0, "v_proj"), (1, "q_proj"), (1, "v_proj")]
    for A, B, scale in blocks.values():
        assert scale == 2.5
        dense = np.linalg.svd(scale * B.double().numpy() @ A.double().numpy(), compute_uv=False)
        np.testing.assert_allclose(X.spectrum(A, B, scale), dense[:6], rtol=1e-10)
        assert dense[6:].max() < 1e-10


def test_factorization_invariance():
    A, B = torch.randn(6, 20).double(), torch.randn(30, 6).double()
    M = torch.randn(6, 6).double() + 5 * torch.eye(6).double()
    np.testing.assert_allclose(X.spectrum(M @ A, B @ torch.linalg.inv(M), 2.), X.spectrum(A, B, 2.), rtol=1e-9)


def test_feature_conventions():
    np.testing.assert_allclose(X.block_features(np.zeros(8)), [np.log(1e-12), 0, 0, 0])
    np.testing.assert_allclose(X.block_features([3.]), [np.log(3), 1, 0, 0])
    np.testing.assert_allclose(X.block_features(np.array([3.] + [0] * 7)), [np.log(3), 1, 0, 0])
    np.testing.assert_allclose(X.block_features(np.ones(32)), [np.log(32) / 2, 1 / 32, 1, .5])


def test_patterns_and_rejections():
    cfg = CFG | {"alpha_pattern": {"layers.1.self_attn.q_proj": 60}}
    b = X.parse_adapter(cfg, adapter(), 2, 20)
    assert b[1, "q_proj"][2] == 10 and b[0, "q_proj"][2] == 2.5
    for bad in ({"use_rslora": True}, {"use_dora": True}, {"init_lora_weights": "pissa"}, {"bias": "all"},
                {"modules_to_save": ["lm_head"]}, {"target_modules": ["q_proj"]}, {"r": 8}, {"peft_type": "IA3"}):
        with pytest.raises(X.Unsupported):
            X.parse_adapter(CFG | bad, adapter(), 2, 20)
    t = adapter(); t.pop(next(iter(t)))
    with pytest.raises(X.Unsupported):
        X.parse_adapter(CFG, t, 2, 20)
    t = adapter(); next(iter(t.values()))[0, 0] = float("nan")
    with pytest.raises(X.Unsupported):
        X.parse_adapter(CFG, t, 2, 20)
    with pytest.raises(X.Unsupported):
        X.parse_adapter(CFG, adapter() | {"model.embed.weight": torch.ones(1)}, 2, 20)


def cohort(n, seed, blocks=8):
    r = np.random.default_rng(seed)
    return r.normal(size=(n, 1, 4)) + r.normal(size=(n, blocks, 4)), np.exp(r.normal(size=(n, blocks)))


def test_aggregations_and_planted_block():
    F, fro = cohort(40, 1)
    m = D.fit(F, fro)
    T, tf = cohort(5, 2)
    T[3, 5, 2] += 40
    s, top, b = D.score(m, T, tf)
    np.testing.assert_allclose(s["D1"], b.mean(1)); np.testing.assert_allclose(s["D2"], b.max(1))
    assert top["D2"][3] == (5, 2) and top["D4"][3] == (5, 2) and s["D2"].argmax() == 3
    assert (s["D1"] <= s["D3"] + 1e-12).all() and (s["D3"] <= s["D2"] + 1e-12).all()


def test_scoring_other_adapters_leaves_fit_alone():
    F, fro = cohort(40, 1)
    m = D.fit(F, fro)
    A, a = cohort(6, 3)
    alone, _, _ = D.score(m, A[:1], a[:1])
    B = A.copy(); B[1:] *= 1e3
    joint, _, _ = D.score(m, B, a)
    for d in alone:
        assert np.isclose(alone[d][0], joint[d][0])
    again = D.fit(F, fro)
    np.testing.assert_array_equal(m["mean"], again["mean"]); np.testing.assert_array_equal(m["rsd"], again["rsd"])


def test_context_excludes_target_and_ridge_matches_closed_form():
    for b, near in enumerate(D.neighbours(4)):
        assert b not in near and len(near) == (2 if b // 2 in (0, 3) else 3)
    r = np.random.default_rng(0)
    X_, Y = r.normal(size=(30, 5)), r.normal(size=(30, 2))
    m = D._ridge_fit(X_, Y, 10.)
    Z = (X_ - X_.mean(0)) / X_.std(0, ddof=1); T = (Y - Y.mean(0)) / Y.std(0, ddof=1)
    big = np.vstack([Z, np.sqrt(10) * np.eye(5)])       # ridge as augmented least squares
    np.testing.assert_allclose(m["W"], np.linalg.lstsq(big, np.vstack([T, np.zeros((5, 2))]), rcond=None)[0])


def test_groups_stay_in_one_fold_and_constants_drop():
    g = [f"g{i // 2}" for i in range(20)]
    f = D.folds(g, 5, 7)
    assert all(f[i] == f[i + 1] for i in range(0, 20, 2)) and np.bincount(f).tolist() == [4] * 5
    F, fro = cohort(40, 1); F[:, 2, 1] = 3.
    m = D.fit(F, fro)
    assert m["dropped"] == 1 and not m["ok"][2, 1]
    with pytest.raises(ValueError):
        D.fit(np.ones_like(F), fro)


def test_threshold_order_ties_and_infinity():
    c = np.arange(1, 21)
    assert D.threshold(np.random.default_rng(0).permutation(c)) == 19
    t = D.threshold([1] * 18 + [5, 5])
    assert t == 5 and not (5 > t)
    assert D.threshold(range(8)) == float("inf") and D.threshold(range(9)) == 8


def test_statistics():
    assert S.auroc([2, 3], [1, 2]) == 0.875 and S.auroc([], [1]) is None
    np.testing.assert_allclose(S.wilson(2, 20), [.0279, .3010], atol=1e-4)
    assert S.rate([])["rate"] is None
    pos, neg = {"a": [3, 4, 5], "b": [3, 4, 5]}, {"a": [1, 2, 3], "b": [1, 2, 3]}
    assert S.paired_auroc(pos, neg, [("a", "b")], draws=50)["difference"]["a-b"]["ci95"] == [0, 0]
    assert S.spearman([1, 2, 3], [.9, .9, .9])["rho"] is None
    assert S.spearman([1, 2], [None, None])["status"] == "no measurements"
    assert S.spearman(range(6), [0, .1, .2, .3, .4, None])["rho"] == pytest.approx(1)
