# qforge-lab-starlight-lightning

A **fused-adjoint-differentiation prototype** (Triton/PyTorch, single GPU) for variational circuits, plus a machine-checked Lean statement of the underlying algebra, plus **our independent replay** of the claims. It was written by an automated research lane (Antigravity, "Starlight-Lightning v2"); this repo is the result of a separate audit. It is a research prototype, **not a PennyLane / Lightning patch**: nothing here has been submitted upstream.

## What is here
| path | what | status |
|---|---|---|
| `src/ANTIGRAVITY_ad1_1_starlight_lightning_v2.py` | the lane's module: adjoint gradients on the GPU for a 12-gate set, multi-observable batching, parity-sector storage | lane code, **unmodified except path redaction** (original sha256 in `PROVENANCE_SHA256.txt`) |
| `bench/` | the lane's `lightning.gpu` benchmark script and a C++/OpenMP reference | lane code |
| `cuda_prototypes/*.cu` | two sketched CUDA kernels (fused Pauli apply; mu-free update/Jacobian) | compile and match a reference on small inputs (lane); **not** integrated into, or tested inside, Lightning |
| `lean/ANTIGRAVITY_AD2_2_FusedAdjointCommutingLayer.lean` | Lean 4.36 proofs of: Pauli-rotation unitarity, the adjoint-gradient identity, and that a commuting diagonal layer gives a simultaneous gradient | see below |
| `results/lane_bench_results.json` | the lane's raw benchmark output | lane data |
| `replay/` | **our** replay scripts and results (`replay_result.json`) | ours |

## Lean: what is and is not proved
Statements in namespace `AntigravityAD22Adjoint`, all with axioms `{propext, Classical.choice, Quot.sound}` only (`replay/lean_axioms.txt`), no `sorry`, accepted by Lean 4.36.0 (Mathlib `fc4f59e5`) and by the nanoda second kernel. Negative controls: two mutated copies (drop Hermiticity; wrong normalisation) fail to compile (`replay/neg_mut_*.out`).
These are **pure linear-algebra lemmas** about `exp(-iθP/2)` and `⟨ψ|U†HU|ψ⟩`. The lane's description "formally certifying the fused kernels" is **too strong**: nothing links the Lean statements to the Triton/CUDA code.

## Our replay of the numerical claims
Independent oracle: our own circuit and Hamiltonian (Heisenberg-type ring, 2 layers RZ / IsingZZ-ring / RX, `4n` Pauli terms), our own random angles (seed 9090), reference gradients from PennyLane `default.qubit` **parameter-shift** (n = 8, 10) and from `lightning.gpu` / `lightning.qubit` **adjoint** (n = 18, 20) (PennyLane 0.45.1, Lightning 0.45.0, cuStateVec 1.15.1, RTX 3090).

| case | max abs gradient diff vs reference | expval diff |
|---|---|---|
| n=8 c128 vs parameter-shift | 1.3e-15 | 3.1e-15 |
| n=10 c128 vs parameter-shift | 9.4e-16 | 8.3e-17 |
| n=18 c128 vs `lightning.gpu` | 1.0e-14 | 3.1e-15 |
| n=18 c128 vs `lightning.qubit` | 1.4e-14 | 6.9e-15 |
| n=20 c64 vs `lightning.gpu` | 1.6e-6 | 5.7e-7 |
| n=20 c64 vs `lightning.qubit` | 1.1e-5 | 5.0e-6 |

So **correctness agrees** with independent references at double-precision round-off (c128) and single-precision tolerance (c64).

**Speed is harness-dependent; treat headline ratios as an upper bound.** In our run (median of 5, one RTX 3090): Starlight 3.39 ms vs `lightning.gpu` 60.0 ms at n=18 c128 (17.7x); 12.3 ms vs 90.8 ms at n=20 c64 (7.4x). The lane reported 8.75x / 3.26x for the same settings with its own circuit. Our reference timings include a forward evaluation plus `qml.grad` (PennyLane tape/Python overhead), whereas Starlight is one fused call, so the ratio is **not a kernel-for-kernel comparison**; it says "faster end-to-end as invoked", nothing more.

**Memory claims.** The lane's "peak VRAM" for Starlight is PyTorch's allocator peak (here 8 MiB at n=18 c128, 16 MiB at n=20 c64), whereas `lightning.gpu` is measured as an `nvidia-smi` board delta (about 300 MiB, which includes the CUDA/cuStateVec contexts). These are different quantities and must not be compared as VRAM ratios.

## Re-running
`replay/make_sl2_copy.sh <scratch dir>` creates a module copy with a harmless `TMP_ROOT`; `replay/sl2_replay.py` needs `torch` + `triton` (GPU), and `PL_PYTHON` pointing to an interpreter with PennyLane and `pennylane-lightning-gpu`. Paths in the scripts were redacted (`/path/to/...`); edit them.

## Not claimed
No QPU, no quantum advantage, nothing about PennyLane maintainers' acceptance, no claim of a faster *Lightning*; only that this prototype reproduces reference gradients and is faster end-to-end in our harness. Mathematics: nothing toward any open problem.

MIT licensed. See `PROVENANCE_SHA256.txt` and `SHA256SUMS`.
