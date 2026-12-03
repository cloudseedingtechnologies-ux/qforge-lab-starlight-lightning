#!/usr/bin/env python3
"""
AD1/AD1.1/bench_pennylane_lightning_gpu.py — Real Compiled PennyLane-Lightning Benchmark (venv-pl)
Runs IDENTICAL circuit + Heisenberg Hamiltonian + precision (c64 / c128) on REAL compiled:
  - lightning.gpu   (cuStateVec 1.15.1 on RTX 3090, called INSIDE parent's single GPU lease!)
  - lightning.qubit (OpenMP C++ backend on CPU)
Reads spec JSON from argv[1] and writes exact timing, VRAM, expval, and gradients to argv[2].
Zero bare asserts.
"""
from __future__ import annotations

import gc
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml


def query_gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def build_heisenberg_hamiltonian(n: int, J: float = 1.0, D: float = 0.6, h: float = 0.35):
    coeffs = []
    ops = []
    for i in range(n):
        j = (i + 1) % n
        coeffs.append(J)
        ops.append(qml.PauliX(i) @ qml.PauliX(j))
        coeffs.append(J)
        ops.append(qml.PauliY(i) @ qml.PauliY(j))
        coeffs.append(D)
        ops.append(qml.PauliZ(i) @ qml.PauliZ(j))
        coeffs.append(h)
        ops.append(qml.PauliZ(i))
    return qml.Hamiltonian(coeffs, ops)


def bench_backend(dev_name: str, n: int, layers: int, theta_flat: np.ndarray, c_dtype: str, reps: int) -> dict[str, Any]:
    dtype = np.complex64 if c_dtype == "c64" else np.complex128
    H = build_heisenberg_hamiltonian(n)
    dev = qml.device(dev_name, wires=n, c_dtype=dtype)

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

    p_arg = qml.numpy.array(theta_flat, requires_grad=True)
    # Warmup
    mem_before = query_gpu_mem_mib() if dev_name == "lightning.gpu" else -1
    val = float(circuit(p_arg))
    g_fn = qml.grad(circuit)
    grad = np.asarray(g_fn(p_arg), dtype=np.float64)
    mem_after = query_gpu_mem_mib() if dev_name == "lightning.gpu" else -1

    times_ms = []
    peak_mem = mem_after
    for _ in range(reps):
        t0 = time.perf_counter()
        grad = np.asarray(g_fn(p_arg), dtype=np.float64)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        if dev_name == "lightning.gpu":
            m_now = query_gpu_mem_mib()
            if m_now > peak_mem:
                peak_mem = m_now

    # Clean up device memory before next size
    del dev, circuit, g_fn
    gc.collect()

    return {
        "backend": dev_name,
        "n": n,
        "layers": layers,
        "c_dtype": c_dtype,
        "reps": reps,
        "median_ms": float(np.median(times_ms)),
        "min_ms": float(np.min(times_ms)),
        "times_ms": [round(x, 4) for x in times_ms],
        "gpu_mem_before_mib": mem_before,
        "gpu_mem_peak_mib": peak_mem,
        "gpu_mem_delta_mib": (peak_mem - mem_before) if (mem_before >= 0 and peak_mem >= 0) else -1,
        "expval": val,
        "grad": grad.tolist(),
    }


def main() -> None:
    spec_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    versions = {}
    for pkg in ("pennylane", "pennylane-lightning", "pennylane-lightning-gpu", "custatevec-cu12"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "missing"

    results = {"versions": versions, "runs": []}
    for case in spec["cases"]:
        n = int(case["n"])
        layers = int(case["layers"])
        c_dtype = str(case["c_dtype"])
        reps = int(case["reps"])
        theta = np.asarray(case["theta"], dtype=np.float64)
        for dev_name in case["backends"]:
            print(f"[venv-pl] {dev_name:15s} n={n:2d} L={layers} {c_dtype} reps={reps}...", flush=True)
            rec = bench_backend(dev_name, n, layers, theta, c_dtype, reps)
            print(
                f"  -> med={rec['median_ms']:.3f} ms | expval={rec['expval']:.10f} | gpu_delta={rec['gpu_mem_delta_mib']} MiB",
                flush=True,
            )
            results["runs"].append(rec)

    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
