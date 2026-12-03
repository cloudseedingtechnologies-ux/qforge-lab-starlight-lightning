// AD1/AD1.1/cpp_ref_adjoint.cpp
// =============================================================================
// Compiled -O3 -march=native -fopenmp C++20 CPU Reference for Starlight-Lightning v2:
//   - X-Mask-Grouped PauliHamiltonian::applyInPlace (zero temporary buffer)
//   - mu-Free Fused Adjoint Differentiation (RZ + IsingZZ + RX variational circuit)
// Benchmarks real compiled OpenMP C++20 throughput and verifies exactness!
// =============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

struct Term {
    double cre, cim;
    uint64_t zmask;
};

struct XGroup {
    uint64_t xmask;
    std::vector<Term> terms;
};

static inline int popc64(uint64_t v) {
    return __builtin_popcountll(v);
}

static void apply_fused_h(
    const std::vector<double>& in_re,
    const std::vector<double>& in_im,
    std::vector<double>& out_re,
    std::vector<double>& out_im,
    const std::vector<XGroup>& groups
) {
    const uint64_t N = in_re.size();
    #pragma omp parallel for schedule(static)
    for (uint64_t idx = 0; idx < N; ++idx) {
        double ar = 0.0, ai = 0.0;
        for (const auto& g : groups) {
            uint64_t src = idx ^ g.xmask;
            double pr = in_re[src], pi = in_im[src];
            double gr = 0.0, gi = 0.0;
            for (const auto& t : g.terms) {
                double sgn = (popc64(src & t.zmask) & 1) ? -1.0 : 1.0;
                gr += sgn * t.cre;
                gi += sgn * t.cim;
            }
            ar += gr * pr - gi * pi;
            ai += gr * pi + gi * pr;
        }
        out_re[idx] = ar;
        out_im[idx] = ai;
    }
}

static void apply_diag_layer(
    std::vector<double>& re,
    std::vector<double>& im,
    int n,
    const double* rz,
    const double* zz,
    double sign
) {
    const uint64_t N = re.size();
    #pragma omp parallel for schedule(static)
    for (uint64_t idx = 0; idx < N; ++idx) {
        double phase = 0.0;
        for (int q = 0; q < n; ++q) {
            int bq = (idx >> q) & 1ULL;
            int bn = (idx >> ((q + 1) % n)) & 1ULL;
            double sz = bq ? -1.0 : 1.0;
            double szz = (bq ^ bn) ? -1.0 : 1.0;
            phase += rz[q] * sz + zz[q] * szz;
        }
        double ang = -0.5 * sign * phase;
        double c = std::cos(ang), s = std::sin(ang);
        double pr = re[idx], pi = im[idx];
        re[idx] = c * pr - s * pi;
        im[idx] = c * pi + s * pr;
    }
}

static void apply_rx(
    std::vector<double>& re,
    std::vector<double>& im,
    int q,
    double theta
) {
    const uint64_t N = re.size();
    const uint64_t bit = 1ULL << q;
    const uint64_t low = bit - 1ULL;
    const uint64_t half = N >> 1;
    const double c = std::cos(0.5 * theta);
    const double s = std::sin(0.5 * theta);
    #pragma omp parallel for schedule(static)
    for (uint64_t p = 0; p < half; ++p) {
        uint64_t i0 = ((p & ~low) << 1) | (p & low);
        uint64_t i1 = i0 | bit;
        double r0 = re[i0], m0 = im[i0];
        double r1 = re[i1], m1 = im[i1];
        re[i0] = c * r0 + s * m1;
        im[i0] = c * m0 - s * r1;
        re[i1] = c * r1 + s * m0;
        im[i1] = c * m1 - s * r0;
    }
}

static double rx_grad_and_uncompute(
    std::vector<double>& lre,
    std::vector<double>& lim,
    std::vector<double>& hre,
    std::vector<double>& him,
    int q,
    double theta
) {
    const uint64_t N = lre.size();
    const uint64_t bit = 1ULL << q;
    const uint64_t low = bit - 1ULL;
    const uint64_t half = N >> 1;
    const double c = std::cos(0.5 * theta);
    const double s = std::sin(0.5 * theta);
    double grad = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:grad)
    for (uint64_t p = 0; p < half; ++p) {
        uint64_t i0 = ((p & ~low) << 1) | (p & low);
        uint64_t i1 = i0 | bit;
        double lr0 = lre[i0], lm0 = lim[i0], lr1 = lre[i1], lm1 = lim[i1];
        double hr0 = hre[i0], hm0 = him[i0], hr1 = hre[i1], hm1 = him[i1];
        // Grad = Im(conj(h0)*l1 + conj(h1)*l0)
        grad += (hr0 * lm1 - hm0 * lr1) + (hr1 * lm0 - hm1 * lr0);
        // Uncompute RX(theta) -> apply RX(-theta) = cos I + i sin X to BOTH lam and hlam
        lre[i0] = c * lr0 - s * lm1;
        lim[i0] = c * lm0 + s * lr1;
        lre[i1] = c * lr1 - s * lm0;
        lim[i1] = c * lm1 + s * lr0;
        hre[i0] = c * hr0 - s * hm1;
        him[i0] = c * hm0 + s * hr1;
        hre[i1] = c * hr1 - s * hm0;
        him[i1] = c * hm1 + s * hr0;
    }
    return grad;
}

static void diag_layer_grad_and_uncompute(
    std::vector<double>& lre,
    std::vector<double>& lim,
    std::vector<double>& hre,
    std::vector<double>& him,
    int n,
    const double* rz,
    const double* zz,
    double* grad_rz,
    double* grad_zz
) {
    const uint64_t N = lre.size();
    int nthr = omp_get_max_threads();
    std::vector<double> thr_rz(nthr * n, 0.0);
    std::vector<double> thr_zz(nthr * n, 0.0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double* my_rz = &thr_rz[tid * n];
        double* my_zz = &thr_zz[tid * n];
        #pragma omp for schedule(static)
        for (uint64_t idx = 0; idx < N; ++idx) {
            double lr = lre[idx], lm = lim[idx];
            double hr = hre[idx], hm = him[idx];
            double ov_im = hr * lm - hm * lr;
            double phase = 0.0;
            for (int q = 0; q < n; ++q) {
                int bq = (idx >> q) & 1ULL;
                int bn = (idx >> ((q + 1) % n)) & 1ULL;
                double sz = bq ? -1.0 : 1.0;
                double szz = (bq ^ bn) ? -1.0 : 1.0;
                my_rz[q] += sz * ov_im;
                my_zz[q] += szz * ov_im;
                phase += rz[q] * sz + zz[q] * szz;
            }
            // Uncompute D(theta) -> D(-theta)
            double ang = +0.5 * phase;
            double c = std::cos(ang), s = std::sin(ang);
            lre[idx] = c * lr - s * lm;
            lim[idx] = c * lm + s * lr;
            hre[idx] = c * hr - s * hm;
            him[idx] = c * hm + s * hr;
        }
    }
    for (int q = 0; q < n; ++q) {
        double sr = 0.0, sz = 0.0;
        for (int t = 0; t < nthr; ++t) {
            sr += thr_rz[t * n + q];
            sz += thr_zz[t * n + q];
        }
        grad_rz[q] = sr;
        grad_zz[q] = sz;
    }
}

static std::vector<XGroup> build_heisenberg_groups(int n, double J = 1.0, double D = 0.6, double h = 0.35) {
    std::map<uint64_t, std::vector<Term>> mp;
    for (int i = 0; i < n; ++i) {
        uint64_t m = (1ULL << i) | (1ULL << ((i + 1) % n));
        mp[m].push_back({J, 0.0, 0ULL});       // XX
        mp[m].push_back({-J, 0.0, m});         // YY: i^2 = -1
        mp[0ULL].push_back({D, 0.0, m});       // ZZ
        mp[0ULL].push_back({h, 0.0, 1ULL << i}); // Z
    }
    std::vector<XGroup> out;
    for (auto& kv : mp) out.push_back({kv.first, kv.second});
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <n> <layers> <angles_txt_file> [reps]\n", argv[0]);
        return 2;
    }
    int n = std::atoi(argv[1]);
    int layers = std::atoi(argv[2]);
    std::string angles_file = argv[3];
    int reps = (argc >= 5) ? std::atoi(argv[4]) : 5;

    std::ifstream ifs(angles_file);
    std::vector<double> theta;
    double v;
    while (ifs >> v) theta.push_back(v);
    if ((int)theta.size() != layers * 3 * n) {
        std::fprintf(stderr, "Angle count mismatch: got %zu expected %d\n", theta.size(), layers * 3 * n);
        return 2;
    }

    auto groups = build_heisenberg_groups(n);
    const uint64_t N = 1ULL << n;
    std::vector<double> lre(N), lim(N), hre(N), him(N);
    std::vector<double> grads(layers * 3 * n, 0.0);

    auto run_once = [&]() -> double {
        double inv_sqrtN = 1.0 / std::sqrt((double)N);
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < N; ++i) {
            lre[i] = inv_sqrtN;
            lim[i] = 0.0;
        }
        for (int l = 0; l < layers; ++l) {
            const double* base = &theta[l * 3 * n];
            apply_diag_layer(lre, lim, n, base, base + n, +1.0);
            for (int q = 0; q < n; ++q) apply_rx(lre, lim, q, base[2 * n + q]);
        }
        apply_fused_h(lre, lim, hre, him, groups);
        double expval = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:expval)
        for (uint64_t i = 0; i < N; ++i) expval += lre[i] * hre[i] + lim[i] * him[i];

        for (int l = layers - 1; l >= 0; --l) {
            const double* base = &theta[l * 3 * n];
            double* gbase = &grads[l * 3 * n];
            for (int q = n - 1; q >= 0; --q) {
                gbase[2 * n + q] = rx_grad_and_uncompute(lre, lim, hre, him, q, base[2 * n + q]);
            }
            diag_layer_grad_and_uncompute(lre, lim, hre, him, n, base, base + n, gbase, gbase + n);
        }
        return expval;
    };

    // Warmup
    double ev = run_once();
    std::vector<double> times_ms;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        ev = run_once();
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    double med_ms = times_ms[times_ms.size() / 2];

    std::printf("{\"n\":%d,\"layers\":%d,\"threads\":%d,\"median_ms\":%.6f,\"expval\":%.16e,\"grads\":[",
                n, layers, omp_get_max_threads(), med_ms, ev);
    for (size_t i = 0; i < grads.size(); ++i) {
        std::printf("%s%.16e", (i ? "," : ""), grads[i]);
    }
    std::printf("]}\n");
    return 0;
}
