"""Run independent commands side by side, one per GPU ("lanes"), for the notebook's `JOB = 'pair'`.

Each lane is its own process that sees only its GPU (CUDA_VISIBLE_DEVICES), runs inside its own clone of the
repo and imports that clone's code (PYTHONPATH=<clone>/src), so two experiments on two branches cannot mix.
One lane failing never stops the other: run_lanes waits for every lane and returns each exit code.
Standard library only.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


def _tail(path: Path, n: int) -> str:
    lines = path.read_text(errors="replace").replace("\r", "\n").splitlines()
    return "\n    ".join(lines[-n:])


def run_lanes(lanes: list[dict], log_dir: str, poll_seconds: float = 300) -> dict[int, int]:
    """lanes: [{"gpu": 0, "repo": "/tmp/rlvr-gpu0", "cmd": "python -m ..."}, ...] -> {gpu: exit code}."""
    log_root = Path(log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    procs, logs = {}, {}
    t0 = time.time()
    for lane in lanes:
        gpu, repo = lane["gpu"], lane["repo"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=f"{repo}/src")
        logs[gpu] = log_root / f"gpu{gpu}.log"
        procs[gpu] = subprocess.Popen(["bash", "-c", lane["cmd"]], cwd=repo, env=env,
                                      stdout=open(logs[gpu], "w"), stderr=subprocess.STDOUT)
        print(f"started GPU {gpu} in {repo} -> {logs[gpu]}\n    {lane['cmd']}")

    while any(p.poll() is None for p in procs.values()):
        time.sleep(poll_seconds)
        print(f"--- {(time.time() - t0) / 60:.0f} min")
        for gpu, p in procs.items():
            state = "running" if p.poll() is None else f"done (exit {p.returncode})"
            print(f"  GPU {gpu}, {state}:\n    {_tail(logs[gpu], 3)}")

    codes = {gpu: p.returncode for gpu, p in procs.items()}
    for gpu in procs:
        print(f"===== GPU {gpu}: exit {codes[gpu]} (last lines)\n    {_tail(logs[gpu], 40)}")
    print(f"all lanes took {(time.time() - t0) / 60:.1f} min")
    return codes
