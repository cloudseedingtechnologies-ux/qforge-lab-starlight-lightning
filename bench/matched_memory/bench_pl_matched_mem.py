#!/usr/bin/env python3
"""
AE1/AE1.1/bench_pl_matched_mem.py — Single-Case Fresh-Subprocess PennyLane-Lightning Worker (venv-pl)
====================================================================================================
Runs ONE (backend, n, layers, c_dtype) benchmark case in a clean fresh Python process so that
BOTH Starlight-Lightning v3 and PennyLane lightning.gpu use 100%-IDENTICAL high-frequency
nvidia-smi board-memory delta sampling (20 ms cadence) starting from the exact same idle baseline!

Records for every row:
  - actual_inner_device, effective_dtype, diff_method, cpu_threads
  - startup_s, warm_median_ms, iqr_ms, transfer_ms, validation_ms
  - matched_board_mem_before_mib, matched_board_mem_peak_mib, matched_board_mem_delta_mib
  - exact expval & full gradient vector!
Zero bare asserts.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class HighFreqBoardMemSampler:
    """Identical 20ms nvidia-smi board-memory sampler used on BOTH Starlight-v3 and lightning.gpu."""

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    @staticmethod
    def read_once() -> int:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            ).strip().splitlines()[0].strip()
            return int(out)
        except Exception:
            return -1

    def start(self) -> int:
        base = self.read_once()
        if base >= 0:
            self.samples.append(base)
        self._thr.start()
        return base

    def stop(self) -> tuple[int, int]:
        self._stop.set()
        self._thr.join(timeout=2.0)
        cur = self.read_once()
        if cur >= 0:
            self.samples.append(cur)
        peak = max(self.samples) if self.samples else -1
        return peak, len(self.samples)

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self.read_once()
            if v >= 0:
                self.samples.append(v)
            self._stop.wait(self.interval_s)


def build_heisenberg_hamiltonian(qml, n: int, J: float = 1.0, D: float = 0.6, h: float = 0.35):
    coeffs, ops = [], []
    for i in range(n):
        j = (i + 1) % n
        coeffs.extend([J, J, D, h])
        ops.extend([
            qml.PauliX(i) @ qml.PauliX(j),
            qml.PauliY(i) @ qml.PauliY(j),
            qml.PauliZ(i) @ qml.PauliZ(j),
            qml.PauliZ(i),
        ])
    return qml.Hamiltonian(coeffs, ops)


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_p = Path(sys.argv[2])

    backend = str(spec["backend"])
    n = int(spec["n"])
    layers = int(spec["layers"])
    c_dtype = str(spec["c_dtype"])
    reps = int(spec["reps"])
    theta = np.asarray(spec["theta"], dtype=np.float64)
    is_gpu = (backend == "lightning.gpu")

    sampler = HighFreqBoardMemSampler(interval_s=0.02)
    mem_before = sampler.start() if is_gpu else -1

    t_start = time.perf_counter()
    import pennylane as qml
    dtype_np = np.complex64 if c_dtype == "c64" else np.complex128
    H = build_heisenberg_hamiltonian(qml, n)
    dev = qml.device(backend, wires=n, c_dtype=dtype_np)

    @qml.qnode(dev, diff_method="adjoint")
    def circuit(params):
        for q in range(n):
            qml.Hadamard(wires=q)
        for l in range(layers):
            base = l * 3 * n
            for q in range(n):
                qml.RZ(params[base + q], wires=q)
            for q in range(n):
                qml.IsingZZ(params[base + n + q], wires=[q, (q + 1) % n])
            for q in range(n):
                qml.RX(params[base + 2 * n + q], wires=q)
        return qml.expval(H)

    p_arg = qml.numpy.array(theta, requires_grad=True)
    g_fn = qml.grad(circuit)
    # Cold warmup call (included in startup_s, excluded from warm_median_ms!)
    ev = float(circuit(p_arg))
    g_warm = np.asarray(g_fn(p_arg), dtype=np.float64)
    startup_s = time.perf_counter() - t_start

    # Warm timed calls
    times_ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        g_raw = g_fn(p_arg)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)

    # Separate transfer/host-conversion + validation timing
    t_tr0 = time.perf_counter()
    grad_np = np.asarray(g_raw, dtype=np.float64).copy()
    transfer_ms = (time.perf_counter() - t_tr0) * 1000.0

    t_val0 = time.perf_counter()
    finite_ok = bool(np.all(np.isfinite(grad_np)) and np.isfinite(ev))
    validation_ms = (time.perf_counter() - t_val0) * 1000.0

    mem_peak, n_mem_samples = sampler.stop() if is_gpu else (-1, 0)
    q25, q50, q75 = np.percentile(times_ms, [25, 50, 75])

    out = {
        "claimed_backend": backend,
        "actual_inner_device": str(getattr(dev, "name", backend)),
        "effective_dtype": "complex64" if c_dtype == "c64" else "complex128",
        "diff_method": "adjoint",
        "cpu_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
        "n": n,
        "layers": layers,
        "c_dtype": c_dtype,
        "reps": reps,
        "startup_s": round(startup_s, 4),
        "warm_median_ms": round(float(q50), 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "transfer_ms": round(transfer_ms, 4),
        "validation_ms": round(validation_ms, 4),
        "times_ms": [round(x, 4) for x in times_ms],
        "matched_board_mem_before_mib": mem_before,
        "matched_board_mem_peak_mib": mem_peak,
        "matched_board_mem_delta_mib": (mem_peak - mem_before) if (is_gpu and mem_before >= 0 and mem_peak >= 0) else -1,
        "matched_board_mem_samples": n_mem_samples,
        "memory_telemetry_caveat": "20ms external nvidia-smi board-memory delta; sub-20ms transient workspaces may escape sampling",
        "gpu_execution_observed": bool(is_gpu and mem_peak > mem_before),
        "finite_ok": finite_ok,
        "expval": ev,
        "grad": grad_np.tolist(),
        "pl_version": importlib.metadata.version("pennylane"),
        "pl_lightning_version": importlib.metadata.version("pennylane-lightning"),
    }
    out_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
