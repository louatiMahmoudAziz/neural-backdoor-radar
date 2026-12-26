import os, subprocess
from radar.common import ROOT


def test_submission_chain_with_a_stub_scheduler(tmp_path):
    """Run submit.sh with a fake sbatch that records the call. No job is submitted."""
    work = tmp_path / "checkout"
    (work / "radar").mkdir(parents=True); (work / "radar" / "__main__.py").touch()
    (work / "slurm").symlink_to(ROOT / "slurm")
    base, bin_, venv = tmp_path / "base", tmp_path / "bin", tmp_path / "venv" / "bin"
    for d in (base, bin_, venv):
        d.mkdir(parents=True)
    for f in ("config.json", "tokenizer.model", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (base / f).touch()
    for path, body in ((bin_ / "sbatch", f'n=$(($(cat {tmp_path}/n 2>/dev/null || echo 0)+1)); echo $n > {tmp_path}/n\n'
                        f'echo "$@" >> {tmp_path}/calls; echo "$n;cluster"'), (venv / "python", f'echo "$@" >> {tmp_path}/stages')):
        path.write_text(f"#!/usr/bin/env bash\n{body}\n"); path.chmod(0o755)
    (work / "cluster.env").write_text(f"export RADAR_RUN={tmp_path}/run RADAR_VENV={venv.parent} RADAR_BASE={base}\n")
    env = os.environ | {"PATH": f"{bin_}:{os.environ['PATH']}"}
    subprocess.run(["bash", "slurm/submit.sh"], cwd=work, env=env, check=True, capture_output=True)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 5 and "--dependency" not in calls[0]
    assert all(f"--dependency={'afterany' if n == 4 else 'afterok'}:{n} --kill-on-invalid-dep=yes" in c for n, c in enumerate(calls[1:], 1))
    subprocess.run(["bash", "slurm/submit.sh", "amended"], cwd=work, env=env, check=True, capture_output=True)
    more = (tmp_path / "calls").read_text().splitlines()[5:]
    assert len(more) == 3 and all("--amended" in c for c in more[:2]) and "--amended" not in more[2]
    assert subprocess.run(["bash", "slurm/submit.sh", "ripples"], cwd=work, env=env, capture_output=True).returncode == 2
    (tmp_path / "run" / "scores.json").touch()
    for mode, jobs in (("ripples", 2), ("ripples-full", 3)):
        if mode == "ripples-full":
            gate = tmp_path / "run-ripples" / "behavior" / "gate.json"
            gate.parent.mkdir(parents=True)
            for text in (None, '{"poison_shows_effect": false,\n "protocol_ok": true}'):
                if text:
                    gate.write_text(text)
                assert subprocess.run(["bash", "slurm/submit.sh", mode], cwd=work, env=env, capture_output=True).returncode == 2
            gate.write_text('{"poison_shows_effect": true,\n "protocol_ok": true}')
        before = len((tmp_path / "calls").read_text().splitlines())
        out = subprocess.run(["bash", "slurm/submit.sh", mode], cwd=work, env=env, check=True, capture_output=True, text=True).stdout
        assert len((tmp_path / "calls").read_text().splitlines()) == before + jobs and "run-ripples/" in out
    args = calls[0].split("slurm/cpu.slurm ")[1].split()
    job = env | {"SLURM_JOB_ID": "1", "SLURMD_NODENAME": "n", "SLURM_SUBMIT_DIR": str(work),
                 "RADAR_RUN": str(tmp_path / "run"), "RADAR_VENV": str(venv.parent)}
    subprocess.run(["bash", str(ROOT / "slurm" / "cpu.slurm"), *args], env=job, check=True, capture_output=True)
    stages = (tmp_path / "stages").read_text().splitlines()
    assert [s.split("radar ")[1].split(" --run")[0] for s in stages] == ["inventory", "fetch --set reviews", "fetch --set smoke", "smoke"]
