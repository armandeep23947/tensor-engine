#pragma once

#include <cuda_fp16.h>

struct HgemmFinalConfig {
    int id;
    int BM;
    int BN;
    int BK;
};

inline HgemmFinalConfig select_hgemm_final_cfg(int M, int N, int K) {
    static constexpr HgemmFinalConfig kConfigs[] = {
        {0,  64,  64, 32},
        {1,  64, 128, 32},
        {2, 128,  64, 32},
        {3, 128, 128, 32},
    };

    constexpr int kNumSMs = 16;      // RTX 3050 Laptop 
    constexpr double kAlpha = 16.0;  // Effective MACs/byte balance

    HgemmFinalConfig best = kConfigs[3];
    double best_cost = 1e300;

    for (const auto& cfg : kConfigs) {
        long long pm = ((long long)(M + cfg.BM - 1) / cfg.BM) * cfg.BM;
        long long pn = ((long long)(N + cfg.BN - 1) / cfg.BN) * cfg.BN;
        long long pk = ((long long)(K + cfg.BK - 1) / cfg.BK) * cfg.BK;

        long long ctas        = (pm / cfg.BM) * (pn / cfg.BN);
        long long ctas_per_sm = (ctas + kNumSMs - 1) / kNumSMs;

        double compute_per_sm = (double)ctas_per_sm * cfg.BM * cfg.BN * pk;
        double bytes_per_sm   = (double)ctas_per_sm * 2.0 * (cfg.BM + cfg.BN) * pk;
        double cost           = compute_per_sm + kAlpha * bytes_per_sm;

        if (cost < best_cost) {
            best_cost = cost;
            best = cfg;
        }
    }
    return best;
}

void launch_hgemm_final_cfg(
    int N, int M, int K,
    __half* x, __half* y, float* z,
    int config_id
);