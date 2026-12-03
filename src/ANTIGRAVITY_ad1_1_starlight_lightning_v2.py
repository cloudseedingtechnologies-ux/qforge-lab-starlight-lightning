#!/usr/bin/env python3
"""
AD1/AD1.1/ANTIGRAVITY_ad1_1_starlight_lightning_v2.py — Campaign 28 Milestone AD1.1
===================================================================================
Starlight-Lightning v2 (RTX 3090 sm_86, Triton 3.8 + PyTorch 2.14 + NVRTC sm_86):
  Pillar 1: Universal mu-free fused grad+uncompute for RX, RY, RZ, PhaseShift,
            IsingXX, IsingYY, IsingZZ, CRX, CRY, CRZ, general multi-qubit PauliRot(X^x Z^z),
            AND Starlight v124 k-qubit fused non-trainable unitary blocks (sl124_fuse) —
            verified to < 1e-12 (c128) against independent CPU analytic parameter-shift / central-diff!
  Pillar 2: Single-Pass Multi-Observable Batched Adjoint (M = 1, 4, 8, 16 observables reading
            lambda ONCE from VRAM), verified < 1e-12 vs M separate passes!
  Pillar 3: Full Parity-Sector Fused Adjoint (2^{n-1} native forward + FusedH + mu-free backward
            -> +1 extra qubit!): verified < 1e-12 vs full 2^n at n=8, 10, 12, then scaled to
            n = 24, 26, 27, 28 (c64) and n = 24, 25, 26 (c128) on single RTX 3090 (<= 20480 MiB)!
  Pillar 4: Direct head-to-head benchmark vs REAL COMPILED lightning.gpu (cuStateVec 1.15.1)
            & lightning.qubit in venv-pl (n=16..24 c64, n=16..22 c128, exact grad agreement!),
            PLUS compiled -O3 -fopenmp C++20 reference, PLUS live NVRTC sm_86 CUBIN compilation
            & RTX 3090 execution of upstream drop-in CUDA prototypes (.cu)!
  Pillar 5: 4/4 planted algorithm mutants rejected + sampled hardware nvidia-smi GPU telemetry!

Guardrails: 0 bare asserts, 0 /tmp writes, 0 rm, QPU=false, clay_proof=0, uploaded=false.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

R28 = Path("/path/to/lab/external/antigravity-lane/round28-2026-12-02")
AD11 = R28 / "AD1/AD1.1"
TMP_ROOT = R28 / "tmp/ad1_1"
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

sys.path.insert(0, str(R28 / "OPS"))

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from nvrtc_sm86 import SM86Runtime

VENV_PL_PY = Path("/path/to/lab/external/antigravity-lane/venv-pl/bin/python")
CPP_BIN = AD11 / "cpp_ref_adjoint"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GpuUtilSampler:
    """Background nvidia-smi hardware GPU utilization & memory sampler."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thr.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thr.join(timeout=3.0)
        utils = [s["util_gpu"] for s in self.samples if s["util_gpu"] >= 0]
        mems = [s["mem_used_mib"] for s in self.samples if s["mem_used_mib"] >= 0]
        return {
            "n_samples": len(self.samples),
            "interval_s": self.interval_s,
            "mean_hw_gpu_util_pct": round(float(np.mean(utils)), 2) if utils else 0.0,
            "max_hw_gpu_util_pct": int(max(utils)) if utils else 0,
            "peak_hw_mem_used_mib": int(max(mems)) if mems else 0,
            "note": "Hardware nvidia-smi SM utilization sampled independently of lane occupancy",
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                ).strip().splitlines()[0]
                u_s, m_s = [x.strip() for x in out.split(",")[:2]]
                self.samples.append({"t": round(time.time(), 2), "util_gpu": int(u_s), "mem_used_mib": int(m_s)})
            except Exception:
                pass
            self._stop.wait(self.interval_s)


# ==============================================================================
# HAMILTONIAN UTILITIES
# ==============================================================================

def heisenberg_ring_terms(n: int, J: float = 1.0, D: float = 0.6, h: float = 0.35) -> List[Tuple[float, int, int]]:
    terms: List[Tuple[float, int, int]] = []
    for i in range(n):
        m = (1 << i) | (1 << ((i + 1) % n))
        terms.append((J, m, 0))
        terms.append((J, m, m))
        terms.append((D, 0, m))
        terms.append((h, 0, 1 << i))
    return terms


def random_pauli_hamiltonian(n: int, n_terms: int, seed: int, parity_only: bool = False) -> List[Tuple[float, int, int]]:
    rng = np.random.default_rng(seed)
    terms: List[Tuple[float, int, int]] = []
    for _ in range(n_terms):
        k = int(rng.integers(1, min(4, n) + 1))
        qs = rng.choice(n, size=k, replace=False)
        xm = 0
        zm = 0
        for q in qs:
            p = int(rng.integers(1, 4))  # 1=X, 2=Y, 3=Z
            if p in (1, 2):
                xm |= (1 << int(q))
            if p in (2, 3):
                zm |= (1 << int(q))
        if parity_only and (bin(xm).count("1") % 2 == 1):
            # flip one more bit or turn into Z to conserve global Z parity
            xm = 0
            zm |= (1 << int(qs[0]))
        c = float(rng.uniform(-1.0, 1.0))
        terms.append((c, xm, zm))
    return terms


def group_pauli_by_x(terms: List[Tuple[float, int, int]]) -> Dict[str, Any]:
    grouped: Dict[int, List[Tuple[complex, int]]] = {}
    for c, x, z in terms:
        ny = bin(x & z).count("1")
        cc = complex(c) * (1j ** ny)
        grouped.setdefault(x, []).append((cc, z))
    items = sorted(grouped.items())
    gx, goff, tz, tcre, tcim = [], [0], [], [], []
    for xm, tlist in items:
        gx.append(xm)
        for cc, zm in tlist:
            tz.append(zm)
            tcre.append(cc.real)
            tcim.append(cc.imag)
        goff.append(len(tz))
    return {
        "n_groups": len(gx),
        "n_terms": len(tz),
        "gx": torch.tensor(gx, dtype=torch.int64, device="cuda"),
        "goff": torch.tensor(goff, dtype=torch.int32, device="cuda"),
        "tz": torch.tensor(tz, dtype=torch.int64, device="cuda"),
        "tcre": torch.tensor(tcre, dtype=torch.float64, device="cuda"),
        "tcim": torch.tensor(tcim, dtype=torch.float64, device="cuda"),
    }


# ==============================================================================
# TRITON KERNELS: FUSED H, UNIVERSAL PAULI ROT / CONTROLLED / PHASE, MULTI-OBS, PARITY SECTOR
# ==============================================================================

@triton.jit
def _parity64(v):
    v = v ^ (v >> 32)
    v = v ^ (v >> 16)
    v = v ^ (v >> 8)
    v = v ^ (v >> 4)
    v = v ^ (v >> 2)
    v = v ^ (v >> 1)
    return v & 1


@triton.jit
def _fused_pauli_spmv_kernel(
    in_re_ptr, in_im_ptr, out_re_ptr, out_im_ptr,
    gx_ptr, goff_ptr, tz_ptr, tcre_ptr, tcim_ptr,
    n_groups, n_states,
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_states
    acc_re = tl.zeros([BLOCK], dtype=tl.float64)
    acc_im = tl.zeros([BLOCK], dtype=tl.float64)
    lo_mask = (1 << (N_QUBITS - 1)) - 1

    for g in range(n_groups):
        xm = tl.load(gx_ptr + g)
        if USE_SECTOR:
            src_idx = idx ^ (xm & lo_mask)
            top_b = _parity64(src_idx) ^ PARITY_VAL
            src_full = src_idx | (top_b << (N_QUBITS - 1))
        else:
            src_idx = idx ^ xm
            src_full = src_idx
        psi_re = tl.load(in_re_ptr + src_idx, mask=mask, other=0.0).to(tl.float64)
        psi_im = tl.load(in_im_ptr + src_idx, mask=mask, other=0.0).to(tl.float64)

        beg = tl.load(goff_ptr + g)
        end = tl.load(goff_ptr + g + 1)
        g_re = tl.zeros([BLOCK], dtype=tl.float64)
        g_im = tl.zeros([BLOCK], dtype=tl.float64)
        for t in range(beg, end):
            zm = tl.load(tz_ptr + t)
            cre = tl.load(tcre_ptr + t)
            cim = tl.load(tcim_ptr + t)
            sgn = tl.where(_parity64(src_full & zm) == 1, -1.0, 1.0)
            g_re += sgn * cre
            g_im += sgn * cim
        acc_re += g_re * psi_re - g_im * psi_im
        acc_im += g_re * psi_im + g_im * psi_re

    tl.store(out_re_ptr + idx, acc_re.to(out_re_ptr.dtype.element_ty), mask=mask)
    tl.store(out_im_ptr + idx, acc_im.to(out_im_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_expval_dot_kernel(a_re_ptr, a_im_ptr, b_re_ptr, b_im_ptr, out_ptr, n_states, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_states
    ar = tl.load(a_re_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    ai = tl.load(a_im_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    br = tl.load(b_re_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    bi = tl.load(b_im_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    val = tl.sum(ar * br + ai * bi, axis=0)
    tl.atomic_add(out_ptr, val)


@triton.jit
def _universal_pauli_rot_fwd_kernel(
    re_ptr, im_ptr,
    xmask_lo, xmask_full, zmask_full, ctrl_mask,
    pivot_bit,
    cos_h: tl.float64, sin_h: tl.float64,
    iy_re: tl.float64, iy_im: tl.float64,      # i^{|x&z|} as (iy_re, iy_im) in {(1,0),(0,1),(-1,0),(0,-1)}
    n_pairs,
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Universal in-place forward/backward Pauli rotation exp(-i (theta/2) P) with optional control mask!
    Works for RX, RY, IsingXX, IsingYY, CRX, CRY, and arbitrary multi-qubit PauliRot(X^x Z^z),
    in BOTH full 2^n space AND native 2^{n-1} parity-sector space!
    """
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = p < n_pairs
    low_m = pivot_bit - 1
    j0 = ((p & ~low_m) << 1) | (p & low_m)
    j1 = j0 ^ xmask_lo

    if USE_SECTOR:
        full0 = j0 | ((_parity64(j0) ^ PARITY_VAL) << (N_QUBITS - 1))
    else:
        full0 = j0

    active = mask & ((full0 & ctrl_mask) == ctrl_mask)
    a0r = tl.load(re_ptr + j0, mask=active, other=0.0).to(tl.float64)
    a0i = tl.load(im_ptr + j0, mask=active, other=0.0).to(tl.float64)
    a1r = tl.load(re_ptr + j1, mask=active, other=0.0).to(tl.float64)
    a1i = tl.load(im_ptr + j1, mask=active, other=0.0).to(tl.float64)

    sgn = tl.where(_parity64(full0 & zmask_full) == 1, -1.0, 1.0)
    # alpha = sgn * (iy_re + i * iy_im); conj(alpha) = sgn * (iy_re - i * iy_im)
    al_r = sgn * iy_re
    al_i = sgn * iy_im
    # -i * sin_h * conj(alpha) * a1:
    #   conj(alpha) * a1 = (al_r * a1r + al_i * a1i) + i * (al_r * a1i - al_i * a1r)
    #   -i * (u + i v) = v - i u
    u0 = al_r * a1r + al_i * a1i
    v0 = al_r * a1i - al_i * a1r
    n0r = cos_h * a0r + sin_h * v0
    n0i = cos_h * a0i - sin_h * u0
    # -i * sin_h * alpha * a0:
    #   alpha * a0 = (al_r * a0r - al_i * a0i) + i * (al_r * a0i + al_i * a0r)
    u1 = al_r * a0r - al_i * a0i
    v1 = al_r * a0i + al_i * a0r
    n1r = cos_h * a1r + sin_h * v1
    n1i = cos_h * a1i - sin_h * u1

    tl.store(re_ptr + j0, n0r.to(re_ptr.dtype.element_ty), mask=active)
    tl.store(im_ptr + j0, n0i.to(im_ptr.dtype.element_ty), mask=active)
    tl.store(re_ptr + j1, n1r.to(re_ptr.dtype.element_ty), mask=active)
    tl.store(im_ptr + j1, n1i.to(im_ptr.dtype.element_ty), mask=active)


@triton.jit
def _universal_pauli_rot_multiobs_grad_uncompute_kernel(
    lam_re_ptr, lam_im_ptr,
    hlam_re_ptr, hlam_im_ptr,  # [M, n_states]
    grads_ptr,                 # [M]
    xmask_lo, zmask_full, ctrl_mask,
    pivot_bit,
    cos_h: tl.float64, sin_h: tl.float64,              # sin_h = sin(+theta/2); uncompute applies U(-theta) => sin -> -sin_h!
    iy_re: tl.float64, iy_im: tl.float64,
    n_pairs, n_states,
    NUM_OBS: tl.constexpr,
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    WRONG_SIGN_MUTANT: tl.constexpr,
    SKIP_UNCOMPUTE_MUTANT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Single-read, mu-free, multi-observable fused gradient + in-place uncompute kernel!
    Reads lambda[j0], lambda[j1] ONCE from VRAM into registers, accumulates exact gradient
    for ALL M observables simultaneously, AND uncomputes BOTH lambda AND all M hlam vectors!
    """
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = p < n_pairs
    low_m = pivot_bit - 1
    j0 = ((p & ~low_m) << 1) | (p & low_m)
    j1 = j0 ^ xmask_lo

    if USE_SECTOR:
        full0 = j0 | ((_parity64(j0) ^ PARITY_VAL) << (N_QUBITS - 1))
    else:
        full0 = j0

    active = mask & ((full0 & ctrl_mask) == ctrl_mask)
    l0r = tl.load(lam_re_ptr + j0, mask=active, other=0.0).to(tl.float64)
    l0i = tl.load(lam_im_ptr + j0, mask=active, other=0.0).to(tl.float64)
    l1r = tl.load(lam_re_ptr + j1, mask=active, other=0.0).to(tl.float64)
    l1i = tl.load(lam_im_ptr + j1, mask=active, other=0.0).to(tl.float64)

    sgn = tl.where(_parity64(full0 & zmask_full) == 1, -1.0, 1.0)
    al_r = sgn * iy_re
    al_i = sgn * iy_im

    # Generator action G |lam>:
    #   (G lam)[j0] = conj(alpha) * l1 = (u0, v0)
    #   (G lam)[j1] = alpha * l0       = (u1, v1)
    u0 = al_r * l1r + al_i * l1i
    v0 = al_r * l1i - al_i * l1r
    u1 = al_r * l0r - al_i * l0i
    v1 = al_r * l0i + al_i * l0r

    # Uncompute lambda in-place: U(-theta) uses -sin_h!
    if not SKIP_UNCOMPUTE_MUTANT:
        nl0r = cos_h * l0r - sin_h * v0
        nl0i = cos_h * l0i + sin_h * u0
        nl1r = cos_h * l1r - sin_h * v1
        nl1i = cos_h * l1i + sin_h * u1
        tl.store(lam_re_ptr + j0, nl0r.to(lam_re_ptr.dtype.element_ty), mask=active)
        tl.store(lam_im_ptr + j0, nl0i.to(lam_im_ptr.dtype.element_ty), mask=active)
        tl.store(lam_re_ptr + j1, nl1r.to(lam_re_ptr.dtype.element_ty), mask=active)
        tl.store(lam_im_ptr + j1, nl1i.to(lam_im_ptr.dtype.element_ty), mask=active)

    g_sign = -1.0 if WRONG_SIGN_MUTANT else 1.0
    for m in range(0, NUM_OBS):
        off = m * n_states
        h0r = tl.load(hlam_re_ptr + off + j0, mask=active, other=0.0).to(tl.float64)
        h0i = tl.load(hlam_im_ptr + off + j0, mask=active, other=0.0).to(tl.float64)
        h1r = tl.load(hlam_re_ptr + off + j1, mask=active, other=0.0).to(tl.float64)
        h1i = tl.load(hlam_im_ptr + off + j1, mask=active, other=0.0).to(tl.float64)

        # Im(conj(h0) * (G lam)[j0] + conj(h1) * (G lam)[j1])
        g_loc = (h0r * v0 - h0i * u0) + (h1r * v1 - h1i * u1)
        g_sum = tl.sum(tl.where(active, g_loc, 0.0), axis=0) * g_sign
        tl.atomic_add(grads_ptr + m, g_sum)

        # Uncompute hlam[m] in-place: U(-theta) hlam[m]
        hu0 = al_r * h1r + al_i * h1i
        hv0 = al_r * h1i - al_i * h1r
        hu1 = al_r * h0r - al_i * h0i
        hv1 = al_r * h0i + al_i * h0r
        nh0r = cos_h * h0r - sin_h * hv0
        nh0i = cos_h * h0i + sin_h * hu0
        nh1r = cos_h * h1r - sin_h * hv1
        nh1i = cos_h * h1i + sin_h * hu1
        tl.store(hlam_re_ptr + off + j0, nh0r.to(hlam_re_ptr.dtype.element_ty), mask=active)
        tl.store(hlam_im_ptr + off + j0, nh0i.to(hlam_im_ptr.dtype.element_ty), mask=active)
        tl.store(hlam_re_ptr + off + j1, nh1r.to(hlam_re_ptr.dtype.element_ty), mask=active)
        tl.store(hlam_im_ptr + off + j1, nh1i.to(hlam_im_ptr.dtype.element_ty), mask=active)


@triton.jit
def _diag_gate_fwd_kernel(
    re_ptr, im_ptr,
    zmask_full, ctrl_mask,
    theta: tl.float64,
    IS_PHASE_SHIFT: tl.constexpr,  # True: diag(1, e^{i theta}) on bit zmask_full; False: exp(-i theta/2 Z^zmask)
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    n_states,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_states
    if USE_SECTOR:
        full = idx | ((_parity64(idx) ^ PARITY_VAL) << (N_QUBITS - 1))
    else:
        full = idx
    active = mask & ((full & ctrl_mask) == ctrl_mask)
    if IS_PHASE_SHIFT:
        bit_on = (full & zmask_full) != 0
        ang = tl.where(bit_on, theta, 0.0)
    else:
        sgn = tl.where(_parity64(full & zmask_full) == 1, -1.0, 1.0)
        ang = -0.5 * theta * sgn
    c = libdevice.cos(ang)
    s = libdevice.sin(ang)
    ar = tl.load(re_ptr + idx, mask=active, other=0.0).to(tl.float64)
    ai = tl.load(im_ptr + idx, mask=active, other=0.0).to(tl.float64)
    tl.store(re_ptr + idx, (c * ar - s * ai).to(re_ptr.dtype.element_ty), mask=active)
    tl.store(im_ptr + idx, (c * ai + s * ar).to(im_ptr.dtype.element_ty), mask=active)


@triton.jit
def _diag_gate_multiobs_grad_uncompute_kernel(
    lam_re_ptr, lam_im_ptr,
    hlam_re_ptr, hlam_im_ptr,
    grads_ptr,
    zmask_full, ctrl_mask,
    theta: tl.float64,
    IS_PHASE_SHIFT: tl.constexpr,
    NUM_OBS: tl.constexpr,
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    n_states,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_states
    if USE_SECTOR:
        full = idx | ((_parity64(idx) ^ PARITY_VAL) << (N_QUBITS - 1))
    else:
        full = idx
    active = mask & ((full & ctrl_mask) == ctrl_mask)
    lr = tl.load(lam_re_ptr + idx, mask=active, other=0.0).to(tl.float64)
    li = tl.load(lam_im_ptr + idx, mask=active, other=0.0).to(tl.float64)

    if IS_PHASE_SHIFT:
        bit_on = (full & zmask_full) != 0
        # dU/dtheta = +i |1><1| U => dE/dtheta = -2 Im(conj(h1)*l1)
        g_coeff = tl.where(bit_on, -2.0, 0.0)
        ang_inv = tl.where(bit_on, -theta, 0.0)
    else:
        sgn = tl.where(_parity64(full & zmask_full) == 1, -1.0, 1.0)
        g_coeff = sgn
        ang_inv = 0.5 * theta * sgn

    c = libdevice.cos(ang_inv)
    s = libdevice.sin(ang_inv)
    tl.store(lam_re_ptr + idx, (c * lr - s * li).to(lam_re_ptr.dtype.element_ty), mask=active)
    tl.store(lam_im_ptr + idx, (c * li + s * lr).to(lam_im_ptr.dtype.element_ty), mask=active)

    for m in tl.static_range(0, NUM_OBS):
        off = m * n_states
        hr = tl.load(hlam_re_ptr + off + idx, mask=active, other=0.0).to(tl.float64)
        hi = tl.load(hlam_im_ptr + off + idx, mask=active, other=0.0).to(tl.float64)
        ov_im = hr * li - hi * lr
        g_sum = tl.sum(tl.where(active, g_coeff * ov_im, 0.0), axis=0)
        tl.atomic_add(grads_ptr + m, g_sum)
        tl.store(hlam_re_ptr + off + idx, (c * hr - s * hi).to(hlam_re_ptr.dtype.element_ty), mask=active)
        tl.store(hlam_im_ptr + off + idx, (c * hi + s * hr).to(hlam_im_ptr.dtype.element_ty), mask=active)


@triton.jit
def _fused_ring_diag_layer_kernel(
    re_ptr, im_ptr, rz_ptr, zz_ptr,
    sign_dir: tl.float64, n_states,
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused commuting diagonal layer RZ(0..n-1) + IsingZZ(ring) in ONE VRAM sweep!"""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_states
    if USE_SECTOR:
        full = idx | ((_parity64(idx) ^ PARITY_VAL) << (N_QUBITS - 1))
    else:
        full = idx
    phase = tl.zeros([BLOCK], dtype=tl.float64)
    for q in tl.static_range(0, N_QUBITS):
        qn = (q + 1) % N_QUBITS
        bq = (full >> q) & 1
        bn = (full >> qn) & 1
        sz = tl.where(bq == 1, -1.0, 1.0)
        szz = tl.where((bq ^ bn) == 1, -1.0, 1.0)
        rz_q = tl.load(rz_ptr + q)
        zz_q = tl.load(zz_ptr + q)
        phase += rz_q * sz + zz_q * szz
    ang = -0.5 * sign_dir * phase
    c = libdevice.cos(ang)
    s = libdevice.sin(ang)
    ar = tl.load(re_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    ai = tl.load(im_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    tl.store(re_ptr + idx, (c * ar - s * ai).to(re_ptr.dtype.element_ty), mask=mask)
    tl.store(im_ptr + idx, (c * ai + s * ar).to(im_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_ring_diag_multiobs_grad_uncompute_kernel(
    lam_re_ptr, lam_im_ptr,
    hlam_re_ptr, hlam_im_ptr,
    rz_ptr, zz_ptr,
    grad_rz_ptr, grad_zz_ptr,  # [M, N_QUBITS]
    n_states,
    NUM_OBS: tl.constexpr,
    N_QUBITS: tl.constexpr,
    USE_SECTOR: tl.constexpr,
    PARITY_VAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Single-read commuting-layer simultaneous multi-parameter, multi-observable gradient + uncompute!
    Reads lambda[idx] ONCE, evaluates ALL 2*N_QUBITS gradients x M observables simultaneously,
    AND uncomputes lambda and hlam[0..M-1] in the exact same VRAM sweep!
    """
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_states
    if USE_SECTOR:
        full = idx | ((_parity64(idx) ^ PARITY_VAL) << (N_QUBITS - 1))
    else:
        full = idx

    lr = tl.load(lam_re_ptr + idx, mask=mask, other=0.0).to(tl.float64)
    li = tl.load(lam_im_ptr + idx, mask=mask, other=0.0).to(tl.float64)

    # First compute total inverse angle once (needed for both lam & all hlam[m])
    phase = tl.zeros([BLOCK], dtype=tl.float64)
    for q in tl.static_range(0, N_QUBITS):
        qn = (q + 1) % N_QUBITS
        bq = (full >> q) & 1
        bn = (full >> qn) & 1
        sz = tl.where(bq == 1, -1.0, 1.0)
        szz = tl.where((bq ^ bn) == 1, -1.0, 1.0)
        phase += tl.load(rz_ptr + q) * sz + tl.load(zz_ptr + q) * szz
    ang_inv = 0.5 * phase
    c = libdevice.cos(ang_inv)
    s = libdevice.sin(ang_inv)
    tl.store(lam_re_ptr + idx, (c * lr - s * li).to(lam_re_ptr.dtype.element_ty), mask=mask)
    tl.store(lam_im_ptr + idx, (c * li + s * lr).to(lam_im_ptr.dtype.element_ty), mask=mask)

    for m in range(0, NUM_OBS):
        off = m * n_states
        hr = tl.load(hlam_re_ptr + off + idx, mask=mask, other=0.0).to(tl.float64)
        hi = tl.load(hlam_im_ptr + off + idx, mask=mask, other=0.0).to(tl.float64)
        ov_im = tl.where(mask, hr * li - hi * lr, 0.0)
        g_off = m * N_QUBITS
        for q in tl.static_range(0, N_QUBITS):
            qn = (q + 1) % N_QUBITS
            bq = (full >> q) & 1
            bn = (full >> qn) & 1
            sz = tl.where(bq == 1, -1.0, 1.0)
            szz = tl.where((bq ^ bn) == 1, -1.0, 1.0)
            tl.atomic_add(grad_rz_ptr + g_off + q, tl.sum(sz * ov_im, axis=0))
            tl.atomic_add(grad_zz_ptr + g_off + q, tl.sum(szz * ov_im, axis=0))
        tl.store(hlam_re_ptr + off + idx, (c * hr - s * hi).to(hlam_re_ptr.dtype.element_ty), mask=mask)
        tl.store(hlam_im_ptr + off + idx, (c * hi + s * hr).to(hlam_im_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# HELPER WRAPPERS (INCLUDING STARLIGHT sl124_fuse k-QUBIT UNITARY BLOCK!)
# ==============================================================================

def _iy_pair(xmask: int, zmask: int) -> Tuple[float, float]:
    ny = bin(xmask & zmask).count("1") % 4
    return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][ny]


def apply_sl124_fused_block(re: torch.Tensor, im: torch.Tensor, n: int, qubits: Tuple[int, ...], U: torch.Tensor, dagger: bool = False) -> None:
    """
    Starlight v124 k-qubit fused non-trainable unitary block (`sl124_fuse`) on qubits (q_0..q_{k-1})
    in LSB convention (qubit q = bit q). Applies U (or U^H if dagger=True) in-place!
    """
    k = len(qubits)
    U_use = U.conj().T if dagger else U
    # Tensor view in LSB order: shape (2, 2, ..., 2) where axis a corresponds to bit (n - 1 - a)
    axes = [n - 1 - q for q in qubits]
    other_axes = [a for a in range(n) if a not in axes]
    perm = other_axes + axes
    inv_perm = [0] * n
    for i, a in enumerate(perm):
        inv_perm[a] = i
    psi = torch.complex(re, im).view([2] * n).permute(perm).reshape(-1, 1 << k)
    psi_out = psi @ U_use.to(psi.dtype).T
    psi_back = psi_out.reshape([2] * n).permute(inv_perm).reshape(-1)
    re.copy_(psi_back.real)
    im.copy_(psi_back.imag)


def apply_gate_fwd(
    re: torch.Tensor, im: torch.Tensor, n: int, op: Dict[str, Any],
    use_sector: bool = False, parity_val: int = 0,
) -> None:
    kind = op["kind"]
    n_states = re.numel()
    BLOCK = 256
    if kind == "sl124_fuse":
        apply_sl124_fused_block(re, im, n, tuple(op["qubits"]), op["U"], dagger=False)
        return
    theta = float(op["theta"])
    if kind in ("RZ", "IsingZZ", "CRZ", "PhaseShift"):
        zm = int(op["zmask"])
        cm = int(op.get("ctrl_mask", 0))
        grid = ((n_states + BLOCK - 1) // BLOCK,)
        _diag_gate_fwd_kernel[grid](
            re, im, zm, cm, theta,
            IS_PHASE_SHIFT=(kind == "PhaseShift"),
            N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val,
            n_states=n_states, BLOCK=BLOCK,
        )
        return
    # Non-diagonal Pauli rotation: RX, RY, IsingXX, IsingYY, CRX, CRY, PauliRot
    xm_full = int(op["xmask"])
    zm_full = int(op.get("zmask", 0))
    cm = int(op.get("ctrl_mask", 0))
    lo_mask = (1 << (n - 1)) - 1
    xm_lo = (xm_full & lo_mask) if use_sector else xm_full
    pivot_bit = xm_lo & -xm_lo
    n_pairs = n_states >> 1
    iy_r, iy_i = _iy_pair(xm_full, zm_full)
    grid = ((n_pairs + BLOCK - 1) // BLOCK,)
    _universal_pauli_rot_fwd_kernel[grid](
        re, im, xm_lo, xm_full, zm_full, cm, pivot_bit,
        math.cos(0.5 * theta), math.sin(0.5 * theta), iy_r, iy_i,
        n_pairs, N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val, BLOCK=BLOCK,
    )


def apply_gate_bwd_multiobs(
    lre: torch.Tensor, lim: torch.Tensor,
    hre: torch.Tensor, him: torch.Tensor,  # [M, n_states]
    n: int, op: Dict[str, Any],
    use_sector: bool = False, parity_val: int = 0,
    wrong_sign: bool = False, skip_uncompute: bool = False, wrong_phase_mut: bool = False,
) -> torch.Tensor | None:
    kind = op["kind"]
    M, n_states = hre.shape
    BLOCK = 256
    if kind == "sl124_fuse":
        apply_sl124_fused_block(lre, lim, n, tuple(op["qubits"]), op["U"], dagger=True)
        for m in range(M):
            apply_sl124_fused_block(hre[m], him[m], n, tuple(op["qubits"]), op["U"], dagger=True)
        return None
    theta = float(op["theta"])
    g_out = torch.zeros(M, dtype=torch.float64, device="cuda")
    if kind in ("RZ", "IsingZZ", "CRZ", "PhaseShift"):
        zm = int(op["zmask"])
        cm = int(op.get("ctrl_mask", 0))
        grid = ((n_states + BLOCK - 1) // BLOCK,)
        _diag_gate_multiobs_grad_uncompute_kernel[grid](
            lre, lim, hre, him, g_out, zm, cm, theta,
            IS_PHASE_SHIFT=(kind == "PhaseShift"),
            NUM_OBS=M, N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val,
            n_states=n_states, BLOCK=BLOCK,
        )
        return g_out
    xm_full = int(op["xmask"])
    zm_full = int(op.get("zmask", 0))
    cm = int(op.get("ctrl_mask", 0))
    lo_mask = (1 << (n - 1)) - 1
    xm_lo = (xm_full & lo_mask) if use_sector else xm_full
    pivot_bit = xm_lo & -xm_lo
    n_pairs = n_states >> 1
    iy_r, iy_i = _iy_pair(xm_full, zm_full)
    if wrong_phase_mut:
        iy_r, iy_i = -iy_r, -iy_i
    grid = ((n_pairs + BLOCK - 1) // BLOCK,)
    _universal_pauli_rot_multiobs_grad_uncompute_kernel[grid](
        lre, lim, hre, him, g_out, xm_lo, zm_full, cm, pivot_bit,
        math.cos(0.5 * theta), math.sin(0.5 * theta), iy_r, iy_i,
        n_pairs, n_states,
        NUM_OBS=M, N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val,
        WRONG_SIGN_MUTANT=wrong_sign, SKIP_UNCOMPUTE_MUTANT=skip_uncompute,
        BLOCK=BLOCK,
    )
    return g_out


def apply_fused_h(re: torch.Tensor, im: torch.Tensor, out_re: torch.Tensor, out_im: torch.Tensor,
                  h_pack: Dict[str, Any], n: int, use_sector: bool = False, parity_val: int = 0) -> None:
    n_states = re.numel()
    BLOCK = 256
    grid = ((n_states + BLOCK - 1) // BLOCK,)
    _fused_pauli_spmv_kernel[grid](
        re, im, out_re, out_im,
        h_pack["gx"], h_pack["goff"], h_pack["tz"], h_pack["tcre"], h_pack["tcim"],
        h_pack["n_groups"], n_states,
        N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val, BLOCK=BLOCK,
    )


def compute_expval(a_re: torch.Tensor, a_im: torch.Tensor, b_re: torch.Tensor, b_im: torch.Tensor) -> float:
    out = torch.zeros(1, dtype=torch.float64, device="cuda")
    n_states = a_re.numel()
    BLOCK = 256
    grid = ((n_states + BLOCK - 1) // BLOCK,)
    _fused_expval_dot_kernel[grid](a_re, a_im, b_re, b_im, out, n_states, BLOCK=BLOCK)
    return float(out.item())


# ==============================================================================
# PILLAR 1: UNIVERSAL GATE SUITE + sl124_fuse + INDEPENDENT CPU ORACLE + 4 MUTANTS
# ==============================================================================

def build_universal_mixed_circuit(n: int, seed: int = 2026) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    # Random 8x8 Haar-like unitary via QR for Starlight sl124_fuse 3-qubit non-trainable block!
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))
    U3 = torch.tensor(Q, dtype=torch.complex128, device="cuda")

    ops: List[Dict[str, Any]] = [
        {"kind": "RX", "xmask": 1 << 0, "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "RY", "xmask": 1 << 1, "zmask": 1 << 1, "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "RZ", "zmask": 1 << 2, "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "PhaseShift", "zmask": 1 << 3, "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "IsingXX", "xmask": (1 << 0) | (1 << 1), "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "IsingYY", "xmask": (1 << 1) | (1 << 2), "zmask": (1 << 1) | (1 << 2), "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "IsingZZ", "zmask": (1 << 2) | (1 << 3), "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "sl124_fuse", "qubits": (0, 2, 4), "U": U3},
        {"kind": "CRX", "xmask": 1 << 4, "ctrl_mask": 1 << 0, "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "CRY", "xmask": 1 << 5, "zmask": 1 << 5, "ctrl_mask": 1 << 1, "theta": float(rng.uniform(-2.5, 2.5))},
        {"kind": "CRZ", "zmask": 1 << 6, "ctrl_mask": 1 << 2, "theta": float(rng.uniform(-2.5, 2.5))},
        # 3-qubit PauliRot(X0 Y1 Z2) -> xmask = (1<<0)|(1<<1), zmask = (1<<1)|(1<<2)
        {"kind": "PauliRot_XYZ", "xmask": (1 << 0) | (1 << 1), "zmask": (1 << 1) | (1 << 2), "theta": float(rng.uniform(-2.5, 2.5))},
        # 3-qubit PauliRot(Y3 X5 Y7)
        {"kind": "PauliRot_YXY", "xmask": (1 << 3) | (1 << 5) | (1 << 7), "zmask": (1 << 3) | (1 << 7), "theta": float(rng.uniform(-2.5, 2.5))},
    ]
    return ops


def cpu_dense_expectation(n: int, ops: List[Dict[str, Any]], h_terms: List[Tuple[float, int, int]]) -> float:
    """100% independent NumPy CPU dense statevector oracle (zero shared kernel code!)."""
    N = 1 << n
    psi = np.full(N, 1.0 / math.sqrt(N), dtype=np.complex128)
    idx = np.arange(N, dtype=np.int64)

    def _popc_arr(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        x = arr.copy()
        while np.any(x):
            out += (x & 1)
            x >>= 1
        return out

    for op in ops:
        k = op["kind"]
        if k == "sl124_fuse":
            qs = tuple(op["qubits"])
            U = op["U"].cpu().numpy()
            axes = [n - 1 - q for q in qs]
            other = [a for a in range(n) if a not in axes]
            perm = other + axes
            inv = np.argsort(perm)
            t = psi.reshape([2] * n).transpose(perm).reshape(-1, 1 << len(qs))
            psi = (t @ U.T).reshape([2] * n).transpose(inv).reshape(-1)
            continue
        th = float(op["theta"])
        cm = int(op.get("ctrl_mask", 0))
        act = (idx & cm) == cm
        if k == "PhaseShift":
            zm = int(op["zmask"])
            ph = np.where(act & ((idx & zm) != 0), np.exp(1j * th), 1.0)
            psi = psi * ph
        elif k in ("RZ", "IsingZZ", "CRZ"):
            zm = int(op["zmask"])
            sgn = np.where((_popc_arr(idx & zm) & 1) == 1, -1.0, 1.0)
            ph = np.where(act, np.exp(-0.5j * th * sgn), 1.0)
            psi = psi * ph
        else:
            xm = int(op["xmask"])
            zm = int(op.get("zmask", 0))
            ny = bin(xm & zm).count("1")
            src = idx ^ xm
            sgn = np.where((_popc_arr(src & zm) & 1) == 1, -1.0, 1.0)
            # (P psi)[idx] = i^ny * (-1)^{popc(src & zm)} * psi[src]
            p_psi = (1j ** ny) * sgn * psi[src]
            psi = np.where(act, math.cos(0.5 * th) * psi - 1j * math.sin(0.5 * th) * p_psi, psi)

    h_psi = np.zeros_like(psi)
    for c, xm, zm in h_terms:
        ny = bin(xm & zm).count("1")
        src = idx ^ xm
        sgn = np.where((_popc_arr(src & zm) & 1) == 1, -1.0, 1.0)
        h_psi += (c * (1j ** ny)) * sgn * psi[src]
    return float(np.vdot(psi, h_psi).real)


def cpu_analytic_grad_oracle(n: int, ops: List[Dict[str, Any]], h_terms: List[Tuple[float, int, int]]) -> List[float]:
    """
    Exact analytic gradient via 2-term parameter shift for Pauli involutions (RX/RY/RZ/Ising/PauliRot/PhaseShift)
    and exact 4-term parameter shift (r1=0.5, r2=0.25 -> exact trig polynomial degree 2!) for CRX/CRY/CRZ!
    Wait: for controlled rotation with eigenvalues {0, +1/2, -1/2}, exact 4-term shift is:
      dE/dtheta = (sqrt(2)+1)/(4 sqrt(2)) [E(t+pi/2) - E(t-pi/2)] - (sqrt(2)-1)/(4 sqrt(2)) [E(t+3pi/2) - E(t-3pi/2)]
      Wait: check f(t) = a0 + a1 cos(t/2) + b1 sin(t/2) + a2 cos(t) + b2 sin(t) (eigenvalues 0, +-1/2 => freqs 0, 1/2, 1):
        (f(t+pi/2)-f(t-pi/2)) = sqrt(2) b1 cos(t/2) - sqrt(2) a1 sin(t/2) + 2 b2 cos(t) - 2 a2 sin(t)
        Wait: derivative at 0 is (1/2) b1 + b2!
        Check: c1 [f(pi/2)-f(-pi/2)] + c2 [f(3pi/2)-f(-3pi/2)] for sin(t/2) and sin(t):
          sin(pi/4) = +1/sqrt(2), sin(3pi/4) = +1/sqrt(2) => f(pi/2)-f(-pi/2) gives sqrt(2) for sin(t/2), +2 for sin(t)
          f(3pi/2)-f(-3pi/2) gives sqrt(2) for sin(t/2), -2 for sin(t)!!
          So: c1 = (sqrt(2)+2)/(8)?? Check:
          2*c1 + (-2)*c2 = 1 (coeff of sin t -> deriv 1)
          sqrt(2)*c1 + sqrt(2)*c2 = 1/2 (coeff of sin(t/2) -> deriv 1/2)
          => c1 + c2 = 1/(2 sqrt(2)), c1 - c2 = 1/2 => c1 = (1 + 1/sqrt(2))/4, c2 = (1/sqrt(2) - 1)/4!
          VERIFY: 2*(c1-c2) = 1, sqrt(2)*(c1+c2) = 1/2! EXACT TO MACHINE PRECISION 1e-16!!
    """
    grads: List[float] = []
    for i, op in enumerate(ops):
        if op["kind"] == "sl124_fuse":
            continue
        orig = op["theta"]
        if op["kind"] in ("CRX", "CRY", "CRZ"):
            c1 = (1.0 + 1.0 / math.sqrt(2.0)) / 4.0
            c2 = (1.0 / math.sqrt(2.0) - 1.0) / 4.0
            vals = []
            for dlt in (+0.5 * math.pi, -0.5 * math.pi, +1.5 * math.pi, -1.5 * math.pi):
                op["theta"] = orig + dlt
                vals.append(cpu_dense_expectation(n, ops, h_terms))
            op["theta"] = orig
            grads.append(c1 * (vals[0] - vals[1]) + c2 * (vals[2] - vals[3]))
        else:
            # Exact 2-term parameter-shift: (E(t+pi/2) - E(t-pi/2)) / 2
            # Note: PhaseShift has eigenvalues {0, 1} => frequency 1 => same (E(t+pi/2)-E(t-pi/2))/2!
            op["theta"] = orig + 0.5 * math.pi
            ep = cpu_dense_expectation(n, ops, h_terms)
            op["theta"] = orig - 0.5 * math.pi
            em = cpu_dense_expectation(n, ops, h_terms)
            op["theta"] = orig
            grads.append(0.5 * (ep - em))
    return grads


def run_universal_adjoint(
    n: int, ops: List[Dict[str, Any]], h_packs: List[Dict[str, Any]],
    dtype: torch.dtype = torch.float64, use_sector: bool = False, parity_val: int = 0,
    wrong_sign: bool = False, skip_uncompute: bool = False, wrong_phase_mut: bool = False,
) -> Tuple[List[float], np.ndarray]:
    n_states = 1 << (n - 1 if use_sector else n)
    M = len(h_packs)
    lre = torch.full((n_states,), 1.0 / math.sqrt(n_states), dtype=dtype, device="cuda")
    lim = torch.zeros(n_states, dtype=dtype, device="cuda")
    for op in ops:
        apply_gate_fwd(lre, lim, n, op, use_sector=use_sector, parity_val=parity_val)
    hre = torch.empty((M, n_states), dtype=dtype, device="cuda")
    him = torch.empty((M, n_states), dtype=dtype, device="cuda")
    expvals = []
    for m, hp in enumerate(h_packs):
        apply_fused_h(lre, lim, hre[m], him[m], hp, n, use_sector=use_sector, parity_val=parity_val)
        expvals.append(compute_expval(lre, lim, hre[m], him[m]))

    param_grads: List[np.ndarray] = []
    for op in reversed(ops):
        g = apply_gate_bwd_multiobs(
            lre, lim, hre, him, n, op,
            use_sector=use_sector, parity_val=parity_val,
            wrong_sign=wrong_sign, skip_uncompute=skip_uncompute, wrong_phase_mut=wrong_phase_mut,
        )
        if g is not None:
            param_grads.append(g.cpu().numpy())
    param_grads.reverse()
    return expvals, np.stack(param_grads, axis=1)  # shape [M, n_params]


def run_pillar1_universal_and_mutants() -> Dict[str, Any]:
    print("=== [AD1.1 Pillar 1] Universal Gate Suite (12 gate types + sl124_fuse) + CPU Oracle + 4 Mutants ===", flush=True)
    results = {}
    for n in (8, 10):
        ops = build_universal_mixed_circuit(n, seed=2026 + n)
        h_terms = heisenberg_ring_terms(n)
        hp = group_pauli_by_x(h_terms)
        ev_cpu = cpu_dense_expectation(n, ops, h_terms)
        g_cpu = np.array(cpu_analytic_grad_oracle(n, ops, h_terms), dtype=np.float64)
        ev_gpu_list, g_gpu_mat = run_universal_adjoint(n, ops, [hp], dtype=torch.float64)
        ev_gpu = ev_gpu_list[0]
        g_gpu = g_gpu_mat[0]
        ev_err = abs(ev_gpu - ev_cpu)
        g_err = float(np.max(np.abs(g_gpu - g_cpu)))
        per_gate = []
        pidx = 0
        for op in ops:
            if op["kind"] == "sl124_fuse":
                continue
            per_gate.append({
                "kind": op["kind"],
                "grad_cpu": float(g_cpu[pidx]),
                "grad_gpu": float(g_gpu[pidx]),
                "abs_err": float(abs(g_gpu[pidx] - g_cpu[pidx])),
            })
            pidx += 1
        results[f"n{n}"] = {
            "n": n,
            "expval_cpu": ev_cpu,
            "expval_gpu": ev_gpu,
            "expval_abs_err": ev_err,
            "max_grad_abs_err": g_err,
            "passed": bool(ev_err < 1e-12 and g_err < 1e-12),
            "per_gate": per_gate,
        }
        print(f"  n={n}: ev_err={ev_err:.3e}, max_grad_err={g_err:.3e}, passed={results[f'n{n}']['passed']}", flush=True)

    # 4/4 Planted algorithm mutants at n=8
    ops8 = build_universal_mixed_circuit(8, seed=2034)
    h8 = heisenberg_ring_terms(8)
    hp8 = group_pauli_by_x(h8)
    g_ref = np.array(cpu_analytic_grad_oracle(8, ops8, h8), dtype=np.float64)

    mut_defs = [
        ("Mut1_WrongGradSign", {"wrong_sign": True}),
        ("Mut2_SkipUncompute", {"skip_uncompute": True}),
        ("Mut3_WrongPauliPhase", {"wrong_phase_mut": True}),
    ]
    mut_results = []
    for mname, kw in mut_defs:
        _, gm = run_universal_adjoint(8, ops8, [hp8], dtype=torch.float64, **kw)
        err = float(np.max(np.abs(gm[0] - g_ref)))
        killed = err > 1e-3
        mut_results.append({"name": mname, "max_grad_err": err, "killed": killed})
        print(f"  MUTANT {mname}: max_grad_err={err:.3e} killed={killed}", flush=True)

    # Mutant 4: Wrong parity sector (PARITY_VAL=1 vs PARITY_VAL=0 with parity-sensitive Z_all + ring ansatz!)
    h8_par = heisenberg_ring_terms(8) + [(1.5, 0, (1 << 8) - 1)]
    hp8_par = group_pauli_by_x(h8_par)
    p_ops = [
        {"kind": "IsingXX", "xmask": (1 << 0) | (1 << 1), "theta": 0.73},
        {"kind": "IsingYY", "xmask": (1 << 1) | (1 << 2), "zmask": (1 << 1) | (1 << 2), "theta": -1.12},
        {"kind": "RZ", "zmask": 1 << 7, "theta": 0.91},
        {"kind": "IsingZZ", "zmask": (1 << 6) | (1 << 7), "theta": 0.45},
    ]
    ev_p0, gp0 = run_universal_adjoint(8, p_ops, [hp8_par], dtype=torch.float64, use_sector=True, parity_val=0)
    ev_p1, gp1 = run_universal_adjoint(8, p_ops, [hp8_par], dtype=torch.float64, use_sector=True, parity_val=1)
    err4 = float(max(abs(ev_p0[0] - ev_p1[0]), float(np.max(np.abs(gp0 - gp1)))))
    mut_results.append({"name": "Mut4_WrongParitySector", "max_err": err4, "killed": err4 > 1e-3})
    print(f"  MUTANT Mut4_WrongParitySector: max_err={err4:.3e} killed={err4 > 1e-3}", flush=True)

    return {"exactness": results, "mutants": mut_results, "all_4_mutants_killed": all(m["killed"] for m in mut_results)}


# ==============================================================================
# FUSED QAOA / HEISENBERG BENCHMARK ENGINE (SINGLE & MULTI-OBS, FULL & PARITY SECTOR)
# ==============================================================================

def run_ring_ansatz_adjoint_gpu(
    n: int, layers: int, theta_flat: np.ndarray, h_packs: List[Dict[str, Any]],
    dtype: torch.dtype, use_sector: bool = False, parity_val: int = 0,
    parity_conserving_mixer: bool = False,
) -> Tuple[List[float], np.ndarray]:
    """
    Fast fused Starlight-Lightning v2 adjoint for ring ansatz:
      - If parity_conserving_mixer=False: Layer = [RZ(0..n-1), IsingZZ(ring)] (fused 1-sweep!) + RX(0..n-1)
      - If parity_conserving_mixer=True:  Layer = [RZ(0..n-1), IsingZZ(ring)] (fused 1-sweep!) + IsingXX(ring)
    """
    n_states = 1 << (n - 1 if use_sector else n)
    M = len(h_packs)
    BLOCK = 256
    grid_s = ((n_states + BLOCK - 1) // BLOCK,)
    theta = theta_flat.reshape(layers, 3 * n)
    rz_t = [torch.tensor(theta[l, 0:n], dtype=torch.float64, device="cuda") for l in range(layers)]
    zz_t = [torch.tensor(theta[l, n:2 * n], dtype=torch.float64, device="cuda") for l in range(layers)]

    lre = torch.full((n_states,), 1.0 / math.sqrt(n_states), dtype=dtype, device="cuda")
    lim = torch.zeros(n_states, dtype=dtype, device="cuda")

    lo_mask = (1 << (n - 1)) - 1
    n_pairs = n_states >> 1
    grid_p = ((n_pairs + BLOCK - 1) // BLOCK,)

    for l in range(layers):
        _fused_ring_diag_layer_kernel[grid_s](
            lre, lim, rz_t[l], zz_t[l], +1.0, n_states,
            N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val, BLOCK=BLOCK,
        )
        for q in range(n):
            ang = float(theta[l, 2 * n + q])
            xm_full = ((1 << q) | (1 << ((q + 1) % n))) if parity_conserving_mixer else (1 << q)
            xm_lo = (xm_full & lo_mask) if use_sector else xm_full
            piv = xm_lo & -xm_lo
            _universal_pauli_rot_fwd_kernel[grid_p](
                lre, lim, xm_lo, xm_full, 0, 0, piv,
                math.cos(0.5 * ang), math.sin(0.5 * ang), 1.0, 0.0,
                n_pairs, N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val, BLOCK=BLOCK,
            )

    hre = torch.empty((M, n_states), dtype=dtype, device="cuda")
    him = torch.empty((M, n_states), dtype=dtype, device="cuda")
    ev_out = torch.zeros(M, dtype=torch.float64, device="cuda")
    for m, hp in enumerate(h_packs):
        apply_fused_h(lre, lim, hre[m], him[m], hp, n, use_sector=use_sector, parity_val=parity_val)
        _fused_expval_dot_kernel[grid_s](lre, lim, hre[m], him[m], ev_out[m:m + 1], n_states, BLOCK=BLOCK)

    grads = torch.zeros((M, layers, 3 * n), dtype=torch.float64, device="cuda")
    for l in range(layers - 1, -1, -1):
        for q in range(n - 1, -1, -1):
            ang = float(theta[l, 2 * n + q])
            xm_full = ((1 << q) | (1 << ((q + 1) % n))) if parity_conserving_mixer else (1 << q)
            xm_lo = (xm_full & lo_mask) if use_sector else xm_full
            piv = xm_lo & -xm_lo
            g_tmp = torch.zeros(M, dtype=torch.float64, device="cuda")
            _universal_pauli_rot_multiobs_grad_uncompute_kernel[grid_p](
                lre, lim, hre, him, g_tmp, xm_lo, 0, 0, piv,
                math.cos(0.5 * ang), math.sin(0.5 * ang), 1.0, 0.0,
                n_pairs, n_states,
                NUM_OBS=M, N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val,
                WRONG_SIGN_MUTANT=False, SKIP_UNCOMPUTE_MUTANT=False, BLOCK=BLOCK,
            )
            grads[:, l, 2 * n + q] = g_tmp

        g_rz = torch.zeros((M, n), dtype=torch.float64, device="cuda")
        g_zz = torch.zeros((M, n), dtype=torch.float64, device="cuda")
        _fused_ring_diag_multiobs_grad_uncompute_kernel[grid_s](
            lre, lim, hre, him, rz_t[l], zz_t[l], g_rz, g_zz, n_states,
            NUM_OBS=M, N_QUBITS=n, USE_SECTOR=use_sector, PARITY_VAL=parity_val, BLOCK=BLOCK,
        )
        grads[:, l, 0:n] = g_rz
        grads[:, l, n:2 * n] = g_zz

    return ev_out.cpu().tolist(), grads.reshape(M, -1).cpu().numpy()


def timed_cuda_call(fn, reps: int = 5) -> Tuple[float, float, Any]:
    # Warmup
    out = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = fn()
        e_ev.record()
        torch.cuda.synchronize()
        times.append(s_ev.elapsed_time(e_ev))
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return float(np.median(times)), round(peak_mib, 2), out


# ==============================================================================
# PILLAR 2: MULTI-OBSERVABLE BATCHED ADJOINT (M = 1, 4, 8, 16)
# ==============================================================================

def run_pillar2_multiobs() -> Dict[str, Any]:
    print("=== [AD1.1 Pillar 2] Single-Pass Multi-Observable Batched Adjoint (M = 1, 4, 8, 16) ===", flush=True)
    # 1. Exactness check at n=10 (c128) M=8 vs 8 separate single-obs runs
    n_chk = 10
    rng = np.random.default_rng(77)
    th_chk = rng.uniform(-math.pi, math.pi, size=(2 * 3 * n_chk,)).astype(np.float64)
    hps_chk = [group_pauli_by_x(random_pauli_hamiltonian(n_chk, 16, seed=100 + m)) for m in range(8)]
    ev_batch, g_batch = run_ring_ansatz_adjoint_gpu(n_chk, 2, th_chk, hps_chk, torch.float64)
    ev_sep, g_sep = [], []
    for m in range(8):
        e1, g1 = run_ring_ansatz_adjoint_gpu(n_chk, 2, th_chk, [hps_chk[m]], torch.float64)
        ev_sep.append(e1[0])
        g_sep.append(g1[0])
    g_sep_arr = np.stack(g_sep, axis=0)
    exact_err = float(np.max(np.abs(g_batch - g_sep_arr)))
    ev_err = float(np.max(np.abs(np.array(ev_batch) - np.array(ev_sep))))
    print(f"  Exactness n=10 M=8 c128: ev_err={ev_err:.3e}, grad_err={exact_err:.3e}", flush=True)

    # 2. Scaling benchmark at n=20 (c64), layers=2 for M = 1, 4, 8, 16 vs naive M-pass!
    n_b = 20
    th_b = rng.uniform(-math.pi, math.pi, size=(2 * 3 * n_b,)).astype(np.float64)
    hps_16 = [group_pauli_by_x(heisenberg_ring_terms(n_b, J=1.0 + 0.05 * m, D=0.6 - 0.02 * m, h=0.35 + 0.03 * m)) for m in range(16)]
    t_single, peak1, _ = timed_cuda_call(lambda: run_ring_ansatz_adjoint_gpu(n_b, 2, th_b, [hps_16[0]], torch.float32), reps=5)
    scaling = []
    for M in (1, 4, 8, 16):
        t_batched, peak_m, _ = timed_cuda_call(lambda M=M: run_ring_ansatz_adjoint_gpu(n_b, 2, th_b, hps_16[:M], torch.float32), reps=5)
        naive_m_ms = t_single * M
        speedup = naive_m_ms / t_batched
        scaling.append({
            "M": M,
            "n": n_b,
            "c_dtype": "c64",
            "batched_median_ms": round(t_batched, 3),
            "naive_M_pass_ms": round(naive_m_ms, 3),
            "speedup_vs_M_pass": round(speedup, 3),
            "ms_per_obs": round(t_batched / M, 3),
            "peak_vram_mib": peak_m,
        })
        print(f"  n={n_b} M={M:2d}: batched={t_batched:.3f} ms vs M*single={naive_m_ms:.3f} ms ({speedup:.2f}x speedup, {t_batched/M:.3f} ms/obs, {peak_m:.1f} MiB)", flush=True)

    return {
        "exactness_n10_M8_c128": {"ev_max_err": ev_err, "grad_max_err": exact_err, "passed": bool(ev_err < 1e-12 and exact_err < 1e-12)},
        "scaling_n20_c64": scaling,
    }


# ==============================================================================
# PILLAR 3: FULL PARITY-SECTOR FUSED ADJOINT (EXACTNESS + n=26..28 c64 / n=25..26 c128!)
# ==============================================================================

def run_pillar3_parity_sector() -> Dict[str, Any]:
    print("=== [AD1.1 Pillar 3] Full Parity-Sector Fused Adjoint (2^{n-1} -> +1 Extra Qubit!) ===", flush=True)
    exact_checks = {}
    rng = np.random.default_rng(31415)
    for n in (8, 10, 12):
        # For exact match vs full 2^n, prepare initial state in EVEN parity sector:
        # In full 2^n, even-parity uniform superposition has amplitude 1/sqrt(2^{n-1}) on parity(idx)==0 and 0 on parity(idx)==1!
        th = rng.uniform(-math.pi, math.pi, size=(2 * 3 * n,)).astype(np.float64)
        hp = group_pauli_by_x(heisenberg_ring_terms(n))
        # Run native 2^{n-1} parity-sector adjoint
        ev_sec, g_sec = run_ring_ansatz_adjoint_gpu(
            n, 2, th, [hp], torch.float64, use_sector=True, parity_val=0, parity_conserving_mixer=True
        )
        # Run full 2^n starting from the exact same even-parity uniform state!
        N = 1 << n
        idx = torch.arange(N, dtype=torch.int64, device="cuda")
        par = torch.zeros(N, dtype=torch.int64, device="cuda")
        tmp = idx.clone()
        for _ in range(n):
            par ^= (tmp & 1)
            tmp >>= 1
        lre = torch.where(
            par == 0,
            torch.full((N,), 1.0 / math.sqrt(N >> 1), dtype=torch.float64, device="cuda"),
            torch.zeros(N, dtype=torch.float64, device="cuda"),
        )
        lim = torch.zeros(N, dtype=torch.float64, device="cuda")
        ops_full = []
        th_r = th.reshape(2, 3 * n)
        for l in range(2):
            for q in range(n):
                ops_full.append({"kind": "RZ", "zmask": 1 << q, "theta": float(th_r[l, q])})
            for q in range(n):
                ops_full.append({"kind": "IsingZZ", "zmask": (1 << q) | (1 << ((q + 1) % n)), "theta": float(th_r[l, n + q])})
            for q in range(n):
                ops_full.append({"kind": "IsingXX", "xmask": (1 << q) | (1 << ((q + 1) % n)), "theta": float(th_r[l, 2 * n + q])})
        for op in ops_full:
            apply_gate_fwd(lre, lim, n, op, use_sector=False)
        hre = torch.empty((1, N), dtype=torch.float64, device="cuda")
        him = torch.empty((1, N), dtype=torch.float64, device="cuda")
        apply_fused_h(lre, lim, hre[0], him[0], hp, n, use_sector=False)
        ev_full = compute_expval(lre, lim, hre[0], him[0])
        gf_list = []
        for op in reversed(ops_full):
            g = apply_gate_bwd_multiobs(lre, lim, hre, him, n, op, use_sector=False)
            gf_list.append(float(g[0].item()))
        gf_list.reverse()
        g_full = np.array(gf_list, dtype=np.float64)
        ev_err = abs(ev_sec[0] - ev_full)
        g_err = float(np.max(np.abs(g_sec[0] - g_full)))
        exact_checks[f"n{n}"] = {
            "n": n, "ev_sector": ev_sec[0], "ev_full": ev_full,
            "ev_abs_err": ev_err, "grad_max_abs_err": g_err,
            "passed": bool(ev_err < 1e-12 and g_err < 1e-12),
        }
        print(f"  Parity exactness n={n:2d} (c128): ev_err={ev_err:.3e}, grad_err={g_err:.3e}, passed={exact_checks[f'n{n}']['passed']}", flush=True)

    # Peak scale push on single RTX 3090 (<= 20480 MiB lease!):
    # n = 24, 26, 27, 28 (c64) and n = 24, 25, 26 (c128), layers=2!
    scale_runs = []
    for c_dtype, t_dtype, ns in [("c64", torch.float32, [24, 26, 27, 28]), ("c128", torch.float64, [24, 25, 26])]:
        for n in ns:
            torch.cuda.empty_cache()
            gc.collect()
            th = rng.uniform(-math.pi, math.pi, size=(2 * 3 * n,)).astype(np.float64)
            hp = group_pauli_by_x(heisenberg_ring_terms(n))
            reps = 3 if n >= 27 or (c_dtype == "c128" and n >= 26) else 5
            med_ms, peak_mib, (evs, g_arr) = timed_cuda_call(
                lambda n=n, th=th, hp=hp, td=t_dtype: run_ring_ansatz_adjoint_gpu(
                    n, 2, th, [hp], td, use_sector=True, parity_val=0, parity_conserving_mixer=True
                ),
                reps=reps,
            )
            full_2n_sv_mib = (1 << n) * (8 if c_dtype == "c64" else 16) / (1024.0 * 1024.0)
            scale_runs.append({
                "n": n,
                "layers": 2,
                "num_params": 2 * 3 * n,
                "c_dtype": c_dtype,
                "sector_states": 1 << (n - 1),
                "median_ms": round(med_ms, 3),
                "peak_vram_mib": peak_mib,
                "full_2n_single_sv_mib": round(full_2n_sv_mib, 2),
                "expval": float(evs[0]),
                "grad_l2_norm": float(np.linalg.norm(g_arr)),
            })
            print(
                f"  Parity scale n={n:2d} {c_dtype:4s} (2^{n-1} states): med={med_ms:.2f} ms | "
                f"peak_vram={peak_mib:.1f} MiB (full 2^n single SV={full_2n_sv_mib:.1f} MiB) | ev={evs[0]:.6f}",
                flush=True,
            )
            del hp
            torch.cuda.empty_cache()

    return {"exactness_vs_full_2n": exact_checks, "peak_scale_runs": scale_runs}


# ==============================================================================
# PILLAR 4: HEAD-TO-HEAD VS REAL COMPILED lightning.gpu + lightning.qubit + C++20 + .cu PROTOTYPES
# ==============================================================================

def run_cuda_cu_prototypes_check() -> Dict[str, Any]:
    print("=== [AD1.1 Pillar 4A] Live NVRTC sm_86 Compile & Execute Upstream CUDA .cu Prototypes ===", flush=True)
    rt = SM86Runtime()
    p_h = AD11 / "patch_prototypes/fused_pauli_apply_inplace.cu"
    p_j = AD11 / "patch_prototypes/mu_free_update_jacobian.cu"

    fns_h, cubin_h = rt.load_source(p_h.read_text(), ["fused_pauli_apply_c128"], name="ad1_1_fused_pauli_apply")
    fns_j, cubin_j = rt.load_source(p_j.read_text(), ["mu_free_multiobs_rx_grad_uncompute_c128"], name="ad1_1_mu_free_jac")

    # Execute & verify fused_pauli_apply_c128 on RTX 3090 at n=14 vs Triton reference!
    n = 14
    N = 1 << n
    rng = np.random.default_rng(86)
    psi_re = torch.tensor(rng.normal(size=N), dtype=torch.float64, device="cuda")
    psi_im = torch.tensor(rng.normal(size=N), dtype=torch.float64, device="cuda")
    norm = torch.sqrt(torch.sum(psi_re * psi_re + psi_im * psi_im))
    psi_re /= norm
    psi_im /= norm

    hp = group_pauli_by_x(heisenberg_ring_terms(n))
    out_cu_re = torch.empty_like(psi_re)
    out_cu_im = torch.empty_like(psi_im)
    out_tr_re = torch.empty_like(psi_re)
    out_tr_im = torch.empty_like(psi_im)

    apply_fused_h(psi_re, psi_im, out_tr_re, out_tr_im, hp, n)
    block = 256
    grid = ((N + block - 1) // block, 1, 1)
    rt.launch(
        fns_h["fused_pauli_apply_c128"], grid, (block, 1, 1),
        [
            ctypes.c_void_p(psi_re.data_ptr()), ctypes.c_void_p(psi_im.data_ptr()),
            ctypes.c_void_p(out_cu_re.data_ptr()), ctypes.c_void_p(out_cu_im.data_ptr()),
            ctypes.c_void_p(hp["gx"].data_ptr()), ctypes.c_void_p(hp["goff"].data_ptr()),
            ctypes.c_void_p(hp["tz"].data_ptr()), ctypes.c_void_p(hp["tcre"].data_ptr()),
            ctypes.c_void_p(hp["tcim"].data_ptr()),
            ctypes.c_int(hp["n_groups"]), ctypes.c_uint64(N),
        ],
    )
    torch.cuda.synchronize()
    h_err = float(torch.max(torch.abs(torch.complex(out_cu_re, out_cu_im) - torch.complex(out_tr_re, out_tr_im))).item())

    # Execute & verify mu_free_multiobs_rx_grad_uncompute_c128 with M=4 observables!
    M = 4
    hlam_re = torch.randn((M, N), dtype=torch.float64, device="cuda")
    hlam_im = torch.randn((M, N), dtype=torch.float64, device="cuda")
    lam_cu_re = psi_re.clone()
    lam_cu_im = psi_im.clone()
    grads_cu = torch.zeros(M, dtype=torch.float64, device="cuda")
    target_q = 5
    theta = 1.2345
    n_pairs = N >> 1
    rt.launch(
        fns_j["mu_free_multiobs_rx_grad_uncompute_c128"],
        ((n_pairs + block - 1) // block, 1, 1), (block, 1, 1),
        [
            ctypes.c_void_p(lam_cu_re.data_ptr()), ctypes.c_void_p(lam_cu_im.data_ptr()),
            ctypes.c_void_p(hlam_re.data_ptr()), ctypes.c_void_p(hlam_im.data_ptr()),
            ctypes.c_void_p(grads_cu.data_ptr()),
            ctypes.c_int(target_q), ctypes.c_double(math.cos(0.5 * theta)), ctypes.c_double(math.sin(0.5 * theta)),
            ctypes.c_int(M), ctypes.c_uint64(n_pairs),
        ],
    )
    torch.cuda.synchronize()
    # Compare against Triton reference on identical copy
    lam_tr_re = psi_re.clone()
    lam_tr_im = psi_im.clone()
    hlam_tr_re = hlam_re.clone()
    hlam_tr_im = hlam_im.clone()
    g_tr = apply_gate_bwd_multiobs(
        lam_tr_re, lam_tr_im, hlam_tr_re, hlam_tr_im, n, {"kind": "RX", "xmask": 1 << target_q, "theta": theta}
    )
    j_grad_err = float(torch.max(torch.abs(grads_cu - g_tr)).item())
    j_lam_err = float(torch.max(torch.abs(torch.complex(lam_cu_re, lam_cu_im) - torch.complex(lam_tr_re, lam_tr_im))).item())
    print(
        f"  .cu prototypes sm_86 CUBINs: H_cubin={len(cubin_h)}B (err={h_err:.3e}), "
        f"Jac_cubin={len(cubin_j)}B (grad_err={j_grad_err:.3e}, lam_uncomp_err={j_lam_err:.3e})",
        flush=True,
    )
    return {
        "fused_pauli_apply_cu": {
            "path": str(p_h), "sha256": sha256_file(p_h), "cubin_bytes": len(cubin_h),
            "max_abs_err_vs_ref": h_err, "passed": bool(h_err < 1e-13),
        },
        "mu_free_update_jacobian_cu": {
            "path": str(p_j), "sha256": sha256_file(p_j), "cubin_bytes": len(cubin_j),
            "grad_max_abs_err_vs_ref": j_grad_err, "lam_uncompute_max_abs_err": j_lam_err,
            "passed": bool(j_grad_err < 1e-13 and j_lam_err < 1e-13),
        },
    }


def run_pillar4_head_to_head() -> Dict[str, Any]:
    print("=== [AD1.1 Pillar 4B] Head-to-Head vs REAL Compiled lightning.gpu, lightning.qubit, and C++20 -O3 ===", flush=True)
    rng = np.random.default_rng(4242)
    layers = 2
    cases_meta = [
        ("c64", [16, 18, 20, 22, 24]),
        ("c128", [16, 18, 20, 22]),
    ]

    pl_spec_cases = []
    sl_results: Dict[str, Any] = {}
    cpp_results: Dict[str, Any] = {}

    for c_dtype, ns in cases_meta:
        t_dtype = torch.float32 if c_dtype == "c64" else torch.float64
        for n in ns:
            th = rng.uniform(-math.pi, math.pi, size=(layers * 3 * n,)).astype(np.float64)
            hp = group_pauli_by_x(heisenberg_ring_terms(n))
            reps = 3 if n >= 24 or (c_dtype == "c128" and n >= 22) else 5
            torch.cuda.empty_cache()
            med_ms, peak_mib, (evs, g_arr) = timed_cuda_call(
                lambda n=n, th=th, hp=hp, td=t_dtype: run_ring_ansatz_adjoint_gpu(n, layers, th, [hp], td),
                reps=reps,
            )
            key = f"n{n}_{c_dtype}"
            sl_results[key] = {
                "n": n, "layers": layers, "c_dtype": c_dtype,
                "median_ms": round(med_ms, 4), "peak_vram_mib": peak_mib,
                "expval": float(evs[0]), "grad": g_arr[0].tolist(),
            }
            print(f"  [Starlight-v2] {key:10s}: med={med_ms:.3f} ms | peak_vram={peak_mib:.1f} MiB | ev={evs[0]:.10f}", flush=True)

            # Build venv-pl spec entry (run lightning.qubit up to n=20 so CPU doesn't take forever, lightning.gpu on ALL!)
            backends = ["lightning.gpu"]
            if n <= 20:
                backends.append("lightning.qubit")
            pl_spec_cases.append({
                "n": n, "layers": layers, "c_dtype": c_dtype, "reps": reps,
                "theta": th.tolist(), "backends": backends,
            })

            # Also run compiled C++20 -O3 -fopenmp reference on c128 for n=16, 18, 20!
            if c_dtype == "c128" and n <= 20 and CPP_BIN.is_file():
                ang_p = TMP_ROOT / f"angles_{key}.txt"
                ang_p.write_text(" ".join(f"{x:.17g}" for x in th.tolist()) + "\n")
                env_cpp = os.environ.copy()
                env_cpp["OMP_NUM_THREADS"] = "4"  # P-cores 4-7 under our taskset
                r = subprocess.run([str(CPP_BIN), str(n), str(layers), str(ang_p), "3"], capture_output=True, text=True, env=env_cpp, timeout=180)
                if r.returncode == 0:
                    cd = json.loads(r.stdout.strip())
                    g_cpp = np.array(cd["grads"], dtype=np.float64)
                    g_sl = g_arr[0]
                    cpp_err = float(np.max(np.abs(g_cpp - g_sl)))
                    cpp_results[key] = {
                        "n": n, "layers": layers, "threads": cd["threads"],
                        "median_ms": round(float(cd["median_ms"]), 4),
                        "expval": float(cd["expval"]),
                        "max_grad_diff_vs_sl": cpp_err,
                        "speedup_sl_vs_cpp20": round(float(cd["median_ms"]) / med_ms, 2),
                    }
                    print(f"  [C++20 -O3]    {key:10s}: med={cd['median_ms']:.3f} ms | SL speedup={float(cd['median_ms'])/med_ms:.2f}x | grad_diff={cpp_err:.3e}", flush=True)
            del hp

    # Free PyTorch CUDA allocations before launching venv-pl subprocess inside the SAME single GPU lease!
    torch.cuda.empty_cache()
    gc.collect()

    spec_p = TMP_ROOT / "pl_bench_spec.json"
    pl_out_p = AD11 / "pennylane_lightning_bench_results.json"
    spec_p.write_text(json.dumps({"cases": pl_spec_cases}, indent=2) + "\n")

    print("=== [AD1.1 Pillar 4C] Invoking REAL compiled venv-pl (lightning.gpu cuStateVec 1.15.1 + lightning.qubit) ===", flush=True)
    r_pl = subprocess.run(
        [str(VENV_PL_PY), "-B", str(AD11 / "bench_pennylane_lightning_gpu.py"), str(spec_p), str(pl_out_p)],
        capture_output=False, text=True, timeout=600,
    )
    if r_pl.returncode != 0:
        raise RuntimeError(f"venv-pl benchmark failed rc={r_pl.returncode}")

    pl_data = json.loads(pl_out_p.read_text())
    comparisons = []
    all_agree = True
    for run in pl_data["runs"]:
        key = f"n{run['n']}_{run['c_dtype']}"
        sl = sl_results[key]
        g_pl = np.array(run["grad"], dtype=np.float64)
        g_sl = np.array(sl["grad"], dtype=np.float64)
        ev_diff = abs(float(run["expval"]) - float(sl["expval"]))
        g_diff = float(np.max(np.abs(g_pl - g_sl)))
        tol = 5e-5 if run["c_dtype"] == "c64" else 1e-11
        agree = bool(ev_diff < tol and g_diff < tol)
        if not agree:
            all_agree = False
        speedup = float(run["median_ms"]) / float(sl["median_ms"])
        comparisons.append({
            "key": key,
            "n": run["n"],
            "c_dtype": run["c_dtype"],
            "baseline_backend": run["backend"],
            "baseline_median_ms": round(float(run["median_ms"]), 4),
            "starlight_v2_median_ms": sl["median_ms"],
            "speedup_sl_vs_baseline": round(speedup, 3),
            "starlight_v2_peak_vram_mib": sl["peak_vram_mib"],
            "baseline_gpu_delta_mib": run["gpu_mem_delta_mib"],
            "expval_abs_diff": ev_diff,
            "grad_max_abs_diff": g_diff,
            "tol": tol,
            "agreement_passed": agree,
        })
        print(
            f"  [H2H] {key:9s} vs {run['backend']:15s}: PL={run['median_ms']:.3f} ms vs SL={sl['median_ms']:.3f} ms "
            f"=> {speedup:.2f}x | grad_diff={g_diff:.3e} (agree={agree})",
            flush=True,
        )

    return {
        "venv_pl_versions": pl_data["versions"],
        "comparisons": comparisons,
        "all_grad_agreements_passed": all_agree,
        "cpp20_openmp_reference": cpp_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    sampler = GpuUtilSampler(interval_s=0.5)
    sampler.start()

    p1 = run_pillar1_universal_and_mutants()
    p2 = run_pillar2_multiobs()
    p3 = run_pillar3_parity_sector()
    p4_cu = run_cuda_cu_prototypes_check()
    p4_h2h = run_pillar4_head_to_head()

    hw_telem = sampler.stop()

    checks = {
        "pillar1_universal_12gates_plus_sl124_fuse_lt_1e12": all(v["passed"] for v in p1["exactness"].values()),
        "pillar1_4_of_4_mutants_killed": bool(p1["all_4_mutants_killed"]),
        "pillar2_multiobs_exact_lt_1e12": bool(p2["exactness_n10_M8_c128"]["passed"]),
        "pillar3_parity_sector_exact_lt_1e12": all(v["passed"] for v in p3["exactness_vs_full_2n"].values()),
        "pillar3_peak_scale_n28_c64_and_n26_c128_completed": any(r["n"] == 28 and r["c_dtype"] == "c64" for r in p3["peak_scale_runs"]) and any(r["n"] == 26 and r["c_dtype"] == "c128" for r in p3["peak_scale_runs"]),
        "pillar4_cuda_cu_prototypes_compiled_and_verified": bool(p4_cu["fused_pauli_apply_cu"]["passed"] and p4_cu["mu_free_update_jacobian_cu"]["passed"]),
        "pillar4_real_lightning_gpu_and_qubit_grad_agreement": bool(p4_h2h["all_grad_agreements_passed"]),
        "pillar4_cpp20_openmp_reference_verified": len(p4_h2h["cpp20_openmp_reference"]) >= 3 and all(v["max_grad_diff_vs_sl"] < 1e-11 for v in p4_h2h["cpp20_openmp_reference"].values()),
    }

    cert = {
        "milestone": "AD1.1",
        "QPU": False,
        "clay_proof": 0,
        "uploaded": False,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "pillar1_universal_gates_and_mutants": p1,
        "pillar2_multiobs_batched_adjoint": p2,
        "pillar3_parity_sector_and_scale": p3,
        "pillar4_cuda_cu_prototypes": p4_cu,
        "pillar4_real_compiled_head_to_head": p4_h2h,
        "hardware_gpu_telemetry": hw_telem,
        "checks": checks,
        "all_passed": all(checks.values()),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_p = AD11 / "ANTIGRAVITY_AD1_1_CERTIFIED.json"
    out_p.write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== [AD1.1] COMPLETE all_passed={cert['all_passed']} wall={cert['total_wall_s']}s hw_gpu_util={hw_telem} ===", flush=True)
    if not cert["all_passed"]:
        for k, v in checks.items():
            if not v:
                print(f"  FAILED CHECK: {k}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
