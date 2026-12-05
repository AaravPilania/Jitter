"""Environment perturbations used to surface timing- and network-sensitive tests."""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator


def _burn():  # pragma: no cover - runs in a child process
    while True:
        pass


@contextmanager
def cpu_stress(workers: int | None = None) -> Iterator[str]:
    """Saturate every CPU core while the block runs."""
    workers = workers or os.cpu_count() or 2
    if shutil.which("stress-ng"):
        proc = subprocess.Popen(["stress-ng", "--cpu", str(workers), "--cpu-load", "100", "--quiet"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            yield f"stress-ng --cpu {workers} --cpu-load 100"
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        return
    procs = [mp.Process(target=_burn, daemon=True) for _ in range(workers)]
    for p in procs:
        p.start()
    try:
        yield f"{workers} busy-loop processes"
    finally:
        for p in procs:
            p.terminate()


def _tc(*args: str) -> bool:
    return subprocess.run(["sudo", "-n", "tc", *args], capture_output=True).returncode == 0


@lru_cache(maxsize=None)
def net_delay_available(dev: str = "lo") -> bool:
    """True only if a netem qdisc can actually be installed (needs tc, sudo and the sch_netem module)."""
    if not shutil.which("tc") or subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        return False
    if not _tc("qdisc", "add", "dev", dev, "root", "netem", "delay", "0ms"):
        return False
    _tc("qdisc", "del", "dev", dev, "root")
    return True


@contextmanager
def net_delay(delay_ms: int = 100, jitter_ms: int = 50, dev: str = "lo") -> Iterator[str]:
    """Add latency to the loopback interface (affects localhost servers/sockets used by tests)."""
    if not net_delay_available():
        raise RuntimeError("network delay needs `tc` and passwordless sudo")
    _tc("qdisc", "del", "dev", dev, "root")
    if not _tc("qdisc", "add", "dev", dev, "root", "netem", "delay", f"{delay_ms}ms", f"{jitter_ms}ms"):
        raise RuntimeError("tc netem failed")
    try:
        yield f"tc netem delay {delay_ms}ms±{jitter_ms}ms on {dev}"
    finally:
        _tc("qdisc", "del", "dev", dev, "root")
