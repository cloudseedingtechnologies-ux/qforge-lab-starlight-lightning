// AD1/AD1.1/patch_prototypes/fused_pauli_apply_inplace.cu
// =============================================================================
// Drop-in CUDA prototype for PennyLaneAI/pennylane-lightning
//   pennylane_lightning/core/simulators/lightning_gpu/observables/ObservablesGPU.hpp:190-210
//
// Replaces the O(T) temporary-buffer + per-term axpy loop in
// Hamiltonian::applyInPlace with an X-Mask-Grouped single-fetch SpMV kernel:
//   - Groups all Pauli terms sharing the same X-flip mask (e.g. I, Z, ZZ, ... -> x_mask=0;
//     XX, YY, XY, YX on the same pair -> identical x_mask!).
//   - Performs ONE global VRAM load of psi[idx ^ x_mask] per X-group instead of
//     allocating `tmp` + reading/writing the entire 2^n statevector 3T-5T times.
//   - Computes exact complex128 (or complex64) output in registers and writes out[idx] ONCE.
// =============================================================================

extern "C" __global__ void fused_pauli_apply_c128(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    const unsigned long long* __restrict__ group_xmasks,
    const int* __restrict__ group_offsets,
    const unsigned long long* __restrict__ term_zmasks,
    const double* __restrict__ term_cre,
    const double* __restrict__ term_cim,
    const int num_groups,
    const unsigned long long n_states
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_states) return;

    double acc_re = 0.0;
    double acc_im = 0.0;

    for (int g = 0; g < num_groups; ++g) {
        unsigned long long xmask = group_xmasks[g];
        unsigned long long src = idx ^ xmask;
        double psi_re = in_re[src];
        double psi_im = in_im[src];

        double g_re = 0.0;
        double g_im = 0.0;
        int beg = group_offsets[g];
        int end = group_offsets[g + 1];
        for (int t = beg; t < end; ++t) {
            unsigned long long zmask = term_zmasks[t];
            int parity = __popcll(src & zmask) & 1;
            double sgn = parity ? -1.0 : 1.0;
            g_re += sgn * term_cre[t];
            g_im += sgn * term_cim[t];
        }
        acc_re += g_re * psi_re - g_im * psi_im;
        acc_im += g_re * psi_im + g_im * psi_re;
    }

    out_re[idx] = acc_re;
    out_im[idx] = acc_im;
}
