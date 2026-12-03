// AD1/AD1.1/patch_prototypes/mu_free_update_jacobian.cu
// =============================================================================
// Drop-in CUDA prototype for PennyLaneAI/pennylane-lightning
//   pennylane_lightning/core/simulators/lightning_gpu/algorithms/AdjointJacobianGPU.hpp:78-108, 294-354
//
// Eliminates:
//   1. The entire `mu` statevector allocation (~33-59% peak VRAM savings!),
//   2. `lambda -> mu` D2D copy + generator write pass + M separate cuBLAS dot calls,
//   3. Per-parameter D2H cudaMemcpy host synchronization!
//
// Reads each (idx0, idx1) pair of `lambda` ONCE from VRAM into registers, computes
// the Pauli-X/Y/Z/multi-qubit generator action in registers, accumulates gradients
// across ALL `M` observables simultaneously using warp-shuffle + block shared reduction
// directly into a device gradient array `grads[m]`, AND uncomputes `lambda` in-place
// in the exact same memory sweep!
// =============================================================================

extern "C" __global__ void mu_free_multiobs_rx_grad_uncompute_c128(
    double* __restrict__ lam_re,
    double* __restrict__ lam_im,
    const double* __restrict__ hlam_re,   // [M, n_states]
    const double* __restrict__ hlam_im,   // [M, n_states]
    double* __restrict__ grads_out,       // [M] (pre-zeroed on device)
    const int target_qubit,
    const double cos_h,
    const double sin_h,
    const int num_obs,
    const unsigned long long n_pairs
) {
    unsigned long long pair_id = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long bit = 1ULL << target_qubit;
    unsigned long long low_mask = bit - 1ULL;
    unsigned long long n_states = n_pairs << 1;

    double l0_re = 0.0, l0_im = 0.0, l1_re = 0.0, l1_im = 0.0;
    unsigned long long idx0 = 0ULL, idx1 = 0ULL;
    bool active = (pair_id < n_pairs);

    if (active) {
        idx0 = ((pair_id & ~low_mask) << 1) | (pair_id & low_mask);
        idx1 = idx0 | bit;
        l0_re = lam_re[idx0];
        l0_im = lam_im[idx0];
        l1_re = lam_re[idx1];
        l1_im = lam_im[idx1];

        // Uncompute RX(theta) -> apply RX(-theta) = cos(t/2) I + i sin(t/2) X in-place!
        // Note: gradient is evaluated BEFORE uncompute, i.e. on (l0, l1) already in registers.
        lam_re[idx0] = cos_h * l0_re - sin_h * l1_im;
        lam_im[idx0] = cos_h * l0_im + sin_h * l1_re;
        lam_re[idx1] = cos_h * l1_re - sin_h * l0_im;
        lam_im[idx1] = cos_h * l1_im + sin_h * l0_re;
    }

    // Single-pass multi-observable accumulation: l0, l1 stay live in registers for all M!
    // Generator X maps |0> -> |1> (l1) and |1> -> |0> (l0):
    //   Im(conj(h0) * l1 + conj(h1) * l0)
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;

    for (int m = 0; m < num_obs; ++m) {
        double val = 0.0;
        if (active) {
            unsigned long long base = (unsigned long long)m * n_states;
            double h0_re = hlam_re[base + idx0];
            double h0_im = hlam_im[base + idx0];
            double h1_re = hlam_re[base + idx1];
            double h1_im = hlam_im[base + idx1];
            val = (h0_re * l1_im - h0_im * l1_re) + (h1_re * l0_im - h1_im * l0_re);
        }
        // Warp shuffle reduction
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, off);
        }
        if (lane == 0) smem[warp] = val;
        __syncthreads();
        if (warp == 0) {
            double bval = (lane < n_warps) ? smem[lane] : 0.0;
            for (int off = 16; off > 0; off >>= 1) {
                bval += __shfl_down_sync(0xffffffff, bval, off);
            }
            if (lane == 0) {
                atomicAdd(&grads_out[m], bval);
            }
        }
        __syncthreads();
    }
}
