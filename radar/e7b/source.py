"""Check the finished diagnostics run. The original runs are checked by the reviewed radar.diagnostics.data.load."""
from ..common import ROOT, digest, file_sha256, read_json
from ..diagnostics.__main__ import CODE, STAGES

NEEDED = ("run_manifest.json", "run_key.json", "integrity_audit.json", "diagnostics_summary.json", "e7_predictions.csv")


def code_hashes(patterns=CODE):
    return {str(p.relative_to(ROOT)): file_sha256(p) for g in patterns for p in sorted(ROOT.glob(g))}


def verify(diag, cfg, hashes, audit):
    """Add checks on the diagnostics run to the audit. Returns its config and its results, or None if a check fails.

    diagnostics_summary.json holds every v1 result at full precision, and the manifest pins its hash."""
    m, key, old = (read_json(diag / f) for f in ("run_manifest.json", "run_key.json", "integrity_audit.json"))
    required = [c for c in old["checks"] if c["required"]]
    audit.add("v1: its integrity audit passed", old["passed"] and not old["failed"] and required and all(c["ok"] for c in required),
              {"required checks passed": f"{sum(c['ok'] for c in required)}/{len(required)}", "failed": old["failed"]})
    audit.add("v1: every stage completed and the original runs stayed unchanged", m["original_runs_unchanged"] is True and
              m["status"] == {s: "completed" for s in ("audit",) + STAGES}, m["status"])
    changed = [f for f, h in m["outputs"].items() if not (diag / f).is_file() or file_sha256(diag / f) != h]
    pinned = set(NEEDED) - {"run_manifest.json"} <= set(m["outputs"])
    audit.add("v1: every recorded output is present and unchanged", pinned and not changed, {"files": len(m["outputs"]), "changed": changed})
    audit.add("v1: it used exactly the original files present now", m["inputs"] == hashes, {"files": len(hashes)})
    now = code_hashes()
    audit.add("v1: its evaluation code is the code in this checkout", m["code"] == now,
              sorted(f for f in m["code"].keys() | now.keys() if m["code"].get(f) != now.get(f)))
    audit.add("v1: it used the committed diagnostics config", m["config"] == read_json(ROOT / cfg["diagnostics_config"]))
    audit.add("v1: its run key matches its manifest", key == {"config": m["config"], "inputs": digest(m["inputs"]), "code": digest(m["code"])})
    return None if audit.failed else (m, read_json(diag / "diagnostics_summary.json"))


def missing(diag):
    return [f"missing: {diag / f}" for f in NEEDED if not (diag / f).is_file()]
