# qforge-lab-starlight-lightning

A **fused-adjoint-differentiation prototype** (Triton/PyTorch, single GPU) for variational circuits, plus a machine-checked Lean statement of the underlying algebra, plus **our independent replay** of the claims. It was written by an automated research lane (Antigravity, "Starlight-Lightning v2"); this repo is the result of a separate audit. It is a research prototype, **not a PennyLane / Lightning patch**: nothing here has been submitted upstream.

## What is here
| path | what | status |
|---|---|---|
| `src/ANTIGRAVITY_ad1_1_starlight_lightning_v2.py` | the lane's module: adjoint gradients on the GPU for a 12-gate set, multi-observable batching, parity-sector storage | lane code, **unmodified except path redaction** (original sha256 in `PROVENANCE_SHA256.txt`) |
| `bench/` | the lane's `lightning.gpu` benchmark script and a C++/OpenMP reference | lane code |
| `cuda_prototypes/*.cu` | two sketched CUDA kernels (fused Pauli apply; mu-free update/Jacobian) | compile and match a reference on small inputs (lane); **not** integrated into, or tested inside, Lightning |
| `lean/ANTIGRAVITY_AD2_2_FusedAdjointCommutingLayer.lean` | Lean 4.36 proofs of: Pauli-rotation unitarity, the adjoint-gradient identity, and that a commuting diagonal layer gives a simultaneous gradient | see below |
| `results/lane_bench_results.json` | the lane's raw C28 benchmark output | lane data |
| `bench/matched_memory/` | C29 matched-telemetry harness: one fresh subprocess per (engine, n, dtype), identical `nvidia-smi` board-memory sampler on both engines | lane code (path-redacted) |
| `results/c29_matched_memory_crossover.json` | C29 table n = 12..22, c64/c128: time, board-memory delta, allocator peak, gradient agreement | extracted from the lane certificate |
| `lean/ANTIGRAVITY_AE2_2_ExactAngleReduction.lean` | 4π-periodicity / 2π sign flip of Pauli rotations, controlled versions, PhaseShift/GlobalPhase 2π-periodicity | see below |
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

## Campaign 29 update (matched memory telemetry, angle-reduction Lean)
**Memory.** The C28 mismatch (allocator peak vs board delta) is fixed in the C29 harness: both engines are now measured by the same external `nvidia-smi` board-memory sampler, from a fresh process, with the allocator peak reported separately. Our reading of the two scripts: the memory method is symmetric. Caveats: (i) the delta is dominated by the CUDA/cuStateVec context (~300 MiB on both sides even at n = 12, where Starlight's allocator peak is 0.07 MiB); (ii) the sampler is nominally 20 ms but each `nvidia-smi` call takes ~40 ms, so effective cadence is ~40-46 ms (108 samples over 5.0 s in our run) and short transients can be missed; (iii) the board reading is device-wide, so other processes on the GPU can leak in. **Result: no memory advantage for Starlight.** Board deltas are comparable, and Starlight is higher at n = 20 c128 (348 vs 316 MiB) and n = 22 c128 (436 vs 364 MiB).

**Timing method still differs.** Starlight is timed with CUDA events around one call; `lightning.gpu` with `perf_counter` around `qml.grad` (includes PennyLane tape/Python overhead). Both are "as invoked" warm medians; neither is a kernel-only number.

**Our C29 replay** (one leased RTX 3090 point, n = 20, c128, 2 layers, our own angles, the lane's two harness scripts run twice each, path-redirected copies): Starlight 10.25 / 10.30 ms vs `lightning.gpu` 81.14 / 80.16 ms (7.9x; lane 6.42x on its angles); board delta 348 vs 316 MiB (identical to the lane's row); allocator peak 32.0 MiB; max gradient difference 5.0e-14, expval difference ≤ 2.2e-15 (`replay/c29/`).

**Naming.** The C29 harness labels the engine "starlight.v3.gpu", but it imports and runs the **v2** fused-adjoint kernel (`src/…_v2.py`). The C29 speed table is therefore a v2 measurement under a better harness, not a new kernel.

**Lean (angle reduction).** `ANTIGRAVITY_AE2_2_ExactAngleReduction.lean`: Lean 4.36.0 OK, axioms {propext, Classical.choice, Quot.sound}, 0 sorry, nanoda 15,957 declarations. Statements read: `U_G(θ+4πk) = U_G(θ)`, `U_G(θ+2π) = −U_G(θ)`, `ctrl(U_G(θ+2π)) ≠ ctrl(U_G(θ))` for Hermitian involutions `G` on a nonempty space, PhaseShift/GlobalPhase controlled 2π-periodic, and exact rational 4π reduction. These are correct and useful as a guard for angle-reduction code, but they are **elementary trigonometric identities**, not new mathematics, and they are not linked to the kernels. Our mutants: claiming 2π-periodicity for `U_G` fails to compile; a planted `sorry` is flagged.

## Re-running
`replay/make_sl2_copy.sh <scratch dir>` creates a module copy with a harmless `TMP_ROOT`; `replay/sl2_replay.py` needs `torch` + `triton` (GPU), and `PL_PYTHON` pointing to an interpreter with PennyLane and `pennylane-lightning-gpu`. Paths in the scripts were redacted (`/path/to/...`); edit them.

## Not claimed
No QPU, no quantum advantage, nothing about PennyLane maintainers' acceptance, no claim of a faster *Lightning*; only that this prototype reproduces reference gradients and is faster end-to-end in our harness. Mathematics: nothing toward any open problem.

MIT licensed. See `PROVENANCE_SHA256.txt` and `SHA256SUMS`.
