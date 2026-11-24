"""What the benchmarks ran on, and how busy the machine was.

Timings are only comparable when the machine is quiet. Every benchmark row records the 1-minute
load average and a short CPU calibration time next to its measurements, so a run that was
disturbed (another job, a game on the same workstation) can be found and repeated.
"""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import time
from typing import Any, Dict

_PAYLOAD = b"\x5a" * (4 << 20)


def calibration_ms(repeats: int = 3) -> float:
    """Best of ``repeats`` timings of a fixed single-thread CPU workload (SHA-256 of 4 MiB)."""
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        hashlib.sha256(_PAYLOAD).digest()
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _git_commit() -> str:
    try:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        out = subprocess.run(["git", "-C", root, "describe", "--always", "--dirty"], capture_output=True, text=True,
                             timeout=5)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return ""


def gpu_snapshot() -> Dict[str, Any]:
    """Name, utilization (%) and used memory (MiB) of GPU 0, or {} without ``nvidia-smi``."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=10)
        name, util, mem = [x.strip() for x in out.stdout.strip().split(",")]
        return {"gpu": name, "gpu_util": float(util), "gpu_mem_mib": float(mem)}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def system_info() -> Dict[str, Any]:
    """Static description of the machine and software (one per benchmark run)."""
    release = platform.release()
    return {
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "usable_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "kernel": release,
        "wsl": "microsoft" in release.lower(),
        "python": platform.python_version(),
        "xgrammar": _version("xgrammar"),
        "numpy": _version("numpy"),
        "torch": _version("torch"),
        "commit": _git_commit(),
        **{k: v for k, v in gpu_snapshot().items() if k == "gpu"},
    }


def load_snapshot(gpu: bool = False) -> Dict[str, Any]:
    """Cheap per-row load indicators: 1-minute load average and the CPU calibration time."""
    snap: Dict[str, Any] = {"load1": os.getloadavg()[0], "calib_ms": calibration_ms()}
    if gpu:
        snap.update({k: v for k, v in gpu_snapshot().items() if k != "gpu"})
    return snap
