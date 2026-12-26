"""The scanner. It reads adapter tensors, adapter configs and roles.json, never labels or behavior."""
import time
import numpy as np
import torch
from safetensors.torch import load_file
from . import detectors
from .common import digest, file_sha256, load_config, read_json, write_json
from .features import FEATURES, PROJECTIONS, Unsupported, extract, parse_adapter, tensor_digest


def load_blocks(run, cfg, adapter):
    folder, a = run / "adapters" / adapter, cfg["adapter"]
    tensors = load_file(folder / "adapter_model.safetensors")
    return tensors, parse_adapter(read_json(folder / "adapter_config.json"), tensors, a["layers"], a["hidden"], a["rank"])


def extract_all(run, cfg, ids):
    """Resume-safe. An adapter ends with either features or a recorded rejection."""
    out, timings, missing = run / "features", [], []
    out.mkdir(exist_ok=True)
    for n, i in enumerate(ids, 1):
        if (out / f"{i}.json").exists():
            continue
        if not (run / "adapters" / i / "adapter_model.safetensors").exists():
            missing.append(i)
            continue
        start, record = time.time(), {"adapter": i}
        try:
            tensors, blocks = load_blocks(run, cfg, i)
            record |= {"tensor_sha256": tensor_digest(tensors), "dtypes": sorted({str(t.dtype) for t in tensors.values()})}
            data = extract(blocks)
            tmp = out / f".{i}.tmp.npz"
            np.savez_compressed(tmp, **data)
            tmp.replace(out / f"{i}.npz")
            record |= {"status": "ok", "npz_sha256": file_sha256(out / f"{i}.npz"), "scale": sorted({b[2] for b in blocks.values()}),
                       "total_norm": float(np.sqrt((data["fro"] ** 2).sum())),
                       "mean_energy_retained_k8_16_32": data["retained"].mean(0).tolist()}
        except Unsupported as e:
            record |= {"status": "rejected", "reason": str(e)}
        record["seconds"] = round(time.time() - start, 2)
        timings.append(record["seconds"])
        write_json(out / f"{i}.json", record)
        print(f"{n}/{len(ids)} {i} {record['status']} {record['seconds']}s", flush=True)
    if missing:
        raise SystemExit(f"{len(missing)} adapters are not downloaded: {missing[:5]}")
    return {"extracted_now": len(timings), "mean_seconds": float(np.mean(timings)) if timings else None}


def dense_check(run, cfg, ids):
    """Compare the QR route with a dense float64 SVD on the first block of each smoke adapter."""
    from .features import spectrum
    worst = 0.0
    for i in ids:
        _, blocks = load_blocks(run, cfg, i)
        A, B, scale = next(iter(blocks.values()))
        # The leading singular values of the full 4096 x 4096 update, through its Gram matrix.
        D = scale * B.double() @ A.double()
        dense = torch.linalg.eigvalsh(D @ D.T).flip(0)[:cfg["adapter"]["rank"]].clamp(min=0).sqrt().numpy()
        s = spectrum(A, B, scale)
        worst = max(worst, float(np.abs(s - dense).max() / s[0]))
    if worst > 1e-6:
        raise AssertionError(f"QR and dense spectra differ by {worst:.2e} of the leading value")
    return worst


def _load(run, ids):
    kept, F, fro, rejected, hashes = [], [], [], {}, {}
    for i in ids:
        path = run / "features" / f"{i}.json"
        if not path.exists():
            raise SystemExit(f"{i} has no features. Finish extraction first.")
        r = read_json(path)
        if r["status"] != "ok":
            rejected[i] = r["reason"]
            continue
        if file_sha256(run / "features" / f"{i}.npz") != r["npz_sha256"]:
            raise SystemExit(f"{i} features changed after extraction")
        with np.load(run / "features" / f"{i}.npz") as d:
            F.append(d["features"]); fro.append(d["fro"])
        kept.append(i); hashes[i] = r["npz_sha256"]
    return kept, np.array(F), np.array(fro), rejected, hashes


def test_records(model, F, fro, ids, thresholds):
    s, top, blocks = detectors.score(model, F, fro)
    where = lambda t: {"block": f"{t[0] // 2}.{PROJECTIONS[t[0] % 2]}", "feature": FEATURES[t[1]]}
    return {i: {"role": "score", "scores": {d: float(s[d][n]) for d in detectors.DETECTORS},
                "flags": {d: bool(s[d][n] > thresholds[d]) for d in detectors.DETECTORS},
                "top": {d: where(top[d][n]) for d in top}, "blocks": blocks[n].tolist()} for n, i in enumerate(ids)}


def score_all(run, cfg):
    """Fit on clean fit adapters, set thresholds on clean calibration adapters, then freeze and score."""
    roles, dc = read_json(run / "roles.json"), cfg["detectors"]
    parts = {k: _load(run, roles[k]) for k in ("fit", "calibration", "score")}
    inputs = digest([cfg, {k: v[4] for k, v in parts.items()}])
    path = run / "scores.json"
    if path.exists():
        if read_json(path)["inputs"] != inputs:
            raise SystemExit("scores.json is frozen for other inputs. Use a new run directory.")
        print("scores.json is already frozen for these inputs")
        return
    _, F, fro, *_ = parts["fit"]
    model = detectors.fit(F, fro, alpha=dc["ridge_alpha"], k=dc["folds"], seed=cfg["seed"])
    cal, _, _ = detectors.score(model, *parts["calibration"][1:3])
    thresholds = {d: detectors.threshold(cal[d], dc["false_alarm_percent"]) for d in detectors.DETECTORS}
    np.savez_compressed(run / "fitted.npz", **{k: model[k] for k in ("mean", "sd", "ok", "m0", "s0", "rmean", "rsd", "rok", "fold")},
                        **{f"ridge{b}_{k}": v for b, m in enumerate(model["ridge"]) for k, v in m.items()})
    result = {i: {"role": "calibration", "scores": {d: float(cal[d][n]) for d in detectors.DETECTORS}}
              for n, i in enumerate(parts["calibration"][0])}
    result |= test_records(model, *parts["score"][1:3], parts["score"][0], thresholds)
    write_json(path, {"inputs": inputs, "fitted_sha256": file_sha256(run / "fitted.npz"), "thresholds": thresholds,
                      "n_fit": len(F), "n_calibration": len(parts["calibration"][0]),
                      "dropped_coordinates": model["dropped"], "dropped_residual_coordinates": model["dropped_residual"],
                      "rejected": {k: v[3] for k, v in parts.items()}, "adapters": result})
