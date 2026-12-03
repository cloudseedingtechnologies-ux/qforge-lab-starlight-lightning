#!/usr/bin/env python3
"""
AE1/AE1.1/bench_sl3_matched_mem.py — Single-Case Fresh-Subprocess Starlight-Lightning v3 Worker (py_gpu)
========================================================================================================
Uses the EXACT SAME 20ms nvidia-smi HighFreqBoardMemSampler and timing schema as bench_pl_matched_mem.py
for 100%-matched memory telemetry comparison against real compiled lightning.gpu!
Secondary Torch allocator peak is reported separately and NEVER compared directly to board delta.
Zero bare asserts.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

R29 = Path("/path/to/lab/external/antigravity-lane/round29-2026-12-02")
TMP_ROOT = R29 / "tmp/ae1_1"
for _d in (TMP_ROOT, TMP_ROOT / "triton_cache", TMP_ROOT / "cuda_cache", TMP_ROOT / "inductor_cache"):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TMPDIR"] = str(TMP_ROOT)
os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMP"] = str(TMP_ROOT)
os.environ["TRITON_CACHE_DIR"] = str(TMP_ROOT / "triton_cache")
os.environ["CUDA_CACHE_PATH"] = str(TMP_ROOT / "cuda_cache")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(TMP_ROOT / "inductor_cache")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_PYDEV = os.path.expanduser("~/.local/pydev/root/usr/include")
if os.path.isdir(_PYDEV) and "C_INCLUDE_PATH" not in os.environ:
    os.environ["C_INCLUDE_PATH"] = _PYDEV + ":" + _PYDEV + "/python3.13"

import numpy as np


class HighFreqBoardMemSampler:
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


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_p = Path(sys.argv[2])

    n = int(spec["n"])
    layers = int(spec["layers"])
    c_dtype = str(spec["c_dtype"])
    reps = int(spec["reps"])
    theta = np.asarray(spec["theta"], dtype=np.float64)

    sampler = HighFreqBoardMemSampler(interval_s=0.02)
    mem_before = sampler.start()

    t_start = time.perf_counter()
    import torch
    sys.path.insert(0, str(Path("/path/to/lab/external/antigravity-lane/round28-2026-12-02/AD1/AD1.1")))
    import ANTIGRAVITY_ad1_1_starlight_lightning_v2 as sl2

    t_dtype = torch.float32 if c_dtype == "c64" else torch.float64
    hp = sl2.group_pauli_by_x(sl2.heisenberg_ring_terms(n))
    # Cold warmup (includes Triton JIT cache load)
    evs, g_warm = sl2.run_ring_ansatz_adjoint_gpu(n, layers, theta, [hp], t_dtype)
    torch.cuda.synchronize()
    startup_s = time.perf_counter() - t_start

    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    for _ in range(reps):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        evs, g_arr = sl2.run_ring_ansatz_adjoint_gpu(n, layers, theta, [hp], t_dtype)
        e_ev.record()
        torch.cuda.synchronize()
        times_ms.append(float(s_ev.elapsed_time(e_ev)))

    alloc_peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)

    t_tr0 = time.perf_counter()
    grad_np = np.asarray(g_arr[0], dtype=np.float64).copy()
    transfer_ms = (time.perf_counter() - t_tr0) * 1000.0

    t_val0 = time.perf_counter()
    ev = float(evs[0])
    finite_ok = bool(np.all(np.isfinite(grad_np)) and np.isfinite(ev))
    validation_ms = (time.perf_counter() - t_val0) * 1000.0

    mem_peak, n_mem_samples = sampler.stop()
    q25, q50, q75 = np.percentile(times_ms, [25, 50, 75])

    out = {
        "claimed_backend": "starlight.v3.gpu",
        "actual_inner_device": f"starlight.v3.triton ({torch.cuda.get_device_name(0)})",
        "effective_dtype": "complex64" if c_dtype == "c64" else "complex128",
        "diff_method": "mu_free_fused_adjoint",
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
        "matched_board_mem_delta_mib": (mem_peak - mem_before) if (mem_before >= 0 and mem_peak >= 0) else -1,
        "matched_board_mem_samples": n_mem_samples,
        "torch_allocator_peak_mib_secondary": alloc_peak_mib,
        "memory_telemetry_caveat": "20ms external nvidia-smi board-memory delta matched with lightning.gpu; torch_allocator_peak_mib_secondary is allocator-only and never compared against board delta",
        "gpu_execution_observed": bool(mem_peak > mem_before),
        "finite_ok": finite_ok,
        "expval": ev,
        "grad": grad_np.tolist(),
    }
    out_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
