// Softmax top-k routing rows for every CUDA family (float64 reference: core/route_ref.zig), a row's bits its own.

// Router logits on mma tiles, K ascending from zero (a row's sums never depend on the row count), and top-k rows.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "common/router_mma.cuh"

using namespace tf_glue;

namespace tf_route {

constexpr int NT = 128;
constexpr int MOST = 8;  // logits a thread holds: up to NT * MOST experts

// The block's largest (value, index), lower index on ties; slots alternate by `parity`: one barrier an iteration.
__device__ __forceinline__ void block_best(float& v, int& i, float (*sv)[NT / 32], int (*si)[NT / 32], int parity) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sv[parity][warp] = v;
        si[parity][warp] = i;
    }
    __syncthreads();
    v = sv[parity][0];
    i = si[parity][0];
    for (int w = 1; w < NT / 32; ++w)
        if (sv[parity][w] > v || (sv[parity][w] == v && si[parity][w] < i)) {
            v = sv[parity][w];
            i = si[parity][w];
        }
}

}  // namespace tf_route

using namespace tf_route;

// route_logits over 32 experts a block (prompt chunks: the input rows are read once per 32 experts).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                  const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                  int M, int D, int E) {
    tf_router_mma::logits<4, 2, 128>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 128 rows and 64 experts a block, eight warps (from 64 rows), the same sums; EFAST block order.
extern "C" __global__ void __launch_bounds__(256) tf_route_logits_wide(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                       const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                       int M, int D, int E) {
    tf_router_mma::logits<8, 2, 64, 8, true>(X, x_ld, W, OUT, M, D, E);
}

// route_logits with three stages of 256 in flight (up to 16 rows, where the router rows' reads set its time).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits_few(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                     const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                     int M, int D, int E) {
    tf_router_mma::logits<4, 3, 256>(X, x_ld, W, OUT, M, D, E);
}

// A row's TOPK largest of NE logits (lower id on ties), bf16(e^(l_k - l_0) / sum); `shared`: slot TOPK gated by NE.
extern "C" __global__ void __launch_bounds__(NT) tf_route_topk(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                               int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
                                                               int shared) {
    __shared__ float sv[2][NT / 32];
    __shared__ int si[2][NT / 32];
    const int r = blockIdx.x;
    const float* row = L + static_cast<long long>(r) * NL;
    float v[MOST];
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int i = threadIdx.x + j * NT;
        v[j] = i < NE ? row[i] : -INFINITY;
    }
    float top = 0.0f, total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < MOST; ++j) {
            const int i = threadIdx.x + j * NT;
            if (v[j] > bv || (v[j] == bv && i < bi)) {
                bv = v[j];
                bi = i;
            }
        }
        block_best(bv, bi, sv, si, k & 1);
        if (k == 0) top = bv;
#pragma unroll
        for (int j = 0; j < MOST; ++j)
            if (threadIdx.x + j * NT == bi) v[j] = -INFINITY;
        const float ex = tf_exp(__fsub_rn(bv, top));
        total = __fadd_rn(total, ex);
        if (threadIdx.x == k) {
            mine = ex;
            pick = bi;
        }
    }
    if (threadIdx.x < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + threadIdx.x] = pick;
        WTS[static_cast<long long>(r) * SLOTS + threadIdx.x] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && threadIdx.x == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
}

// Ultrafast rows' experts (cuda_ultrafast.zig), one block of 256 threads, M <= 64 rows, NE <= 512 experts. It runs
// after tf_route_topk on the same rows and rewrites only the rows with FAST[r] != 0, so every other row keeps its
// exact picks and weights. The set starts from the other rows' picks (their experts load anyway) and each fast row's
// top KEEP, then grows to BUDGET by the fast rows' routing mass; each fast row keeps its TOPK best candidates inside
// the set, weighted over its full top-TOPK mass (PARSEVAL) or over the mass it kept. A slot left empty gets expert NE
// (the shared slot's id) at weight 0. The mass is summed in fixed point (2^-32 steps), so the sum and the set don't
// depend on the order the rows' warps add in: the same rows give the same set.
extern "C" __global__ void __launch_bounds__(256) tf_route_topk_budget(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                                      int* __restrict__ PICK, float* __restrict__ WTS,
                                                                      int SLOTS, int shared, int M,
                                                                      const int* __restrict__ FAST, int KEEP, int BUDGET,
                                                                      int PARSEVAL) {
    constexpr int MAX_M = 64;
    constexpr int MAX_E = 512;
    constexpr int CANDS = 32;
    __shared__ uint32_t in_set[MAX_E / 32];
    __shared__ unsigned long long score[MAX_E];
    __shared__ int cand_id[MAX_M][CANDS];
    __shared__ float cand_p[MAX_M][CANDS];
    __shared__ float row_sum_topk[MAX_M];
    __shared__ int fast[MAX_M];
    __shared__ long long red_v[8];
    __shared__ int red_i[8];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    if (t < MAX_E / 32) in_set[t] = 0u;
    if (t < M) fast[t] = FAST[t] != 0;
    score[t] = 0ull;
    score[t + 256] = 0ull;
    __syncthreads();

    // Phase 1: a fast row ranks its top 32 candidates by probability and marks its top KEEP; another row marks its picks.
    for (int r = warp; r < M; r += 8) {
        if (!fast[r]) {
            if (lane < TOPK) {
                const int e = PICK[static_cast<long long>(r) * SLOTS + lane];
                if (e >= 0 && e < NE) atomicOr(&in_set[e >> 5], 1u << (e & 31));
            }
            continue;
        }
        const float* row = L + static_cast<long long>(r) * NL;
        float v[16];
        float vmax = -INFINITY;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + j * 32;
            const float x = (e < NE) ? row[e] : -INFINITY;
            v[j] = x;
            if (x > vmax) vmax = x;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));

        float p[16];
        float z = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + j * 32;
            const float ex = (e < NE) ? tf_exp(__fsub_rn(v[j], vmax)) : 0.0f;
            p[j] = ex;
            z = __fadd_rn(z, ex);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) z = __fadd_rn(z, __shfl_xor_sync(0xffffffffu, z, off));
        const float inv_z = (z > 0.0f) ? __fdiv_rn(1.0f, z) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j] = __fmul_rn(p[j], inv_z);

        float sum_topk = 0.0f;
        for (int c = 0; c < CANDS; ++c) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + j * 32;
                if (e < NE && (p[j] > bv || (p[j] == bv && e < bi))) {
                    bv = p[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (lane + j * 32 == bi) p[j] = -1.0f;
            }
            if (lane == 0) {
                cand_id[r][c] = bi;
                cand_p[r][c] = (bv > 0.0f) ? bv : 0.0f;
                if (c < TOPK && bv > 0.0f) sum_topk = __fadd_rn(sum_topk, bv);
                if (bi < NE && bv > 0.0f) {
                    if (c < KEEP) atomicOr(&in_set[bi >> 5], 1u << (bi & 31));
                    // a candidate past TOPK counts a quarter
                    atomicAdd(&score[bi], __float2ull_rn(__fmul_rn((c < TOPK) ? bv : __fmul_rn(0.25f, bv), 4294967296.0f)));
                }
            }
        }
        if (lane == 0) row_sum_topk[r] = sum_topk;
    }
    __syncthreads();

    // Phase 2: the set grows to BUDGET with the highest-scoring experts left (lower id on ties).
    int cnt = 0;
#pragma unroll
    for (int w = 0; w < MAX_E / 32; ++w) cnt += __popc(in_set[w]);
    const int target_b = min(NE, max(cnt, BUDGET));
    while (cnt < target_b) {
        long long bv = -1;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = t + j * 256;
            if (e < NE && ((in_set[e >> 5] >> (e & 31)) & 1u) == 0u) {
                const long long sv = static_cast<long long>(score[e]);
                if (sv > bv || (sv == bv && e < bi)) {
                    bv = sv;
                    bi = e;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const long long ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            red_v[warp] = bv;
            red_i[warp] = bi;
        }
        __syncthreads();
        long long best_v = red_v[0];
        int best_i = red_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (red_v[w] > best_v || (red_v[w] == best_v && red_i[w] < best_i)) {
                best_v = red_v[w];
                best_i = red_i[w];
            }
        }
        if (best_v <= 0 || best_i >= NE) break;
        if (t == 0) in_set[best_i >> 5] |= (1u << (best_i & 31));
        __syncthreads();
        cnt += 1;
    }

    // Phase 3: each fast row keeps up to TOPK of its candidates inside the set, in rank order.
    const unsigned below = (1u << lane) - 1u;
    for (int r = warp; r < M; r += 8) {
        if (!fast[r]) continue;
        if (lane < TOPK) {
            PICK[static_cast<long long>(r) * SLOTS + lane] = NE;
            WTS[static_cast<long long>(r) * SLOTS + lane] = 0.0f;
        }
        __syncwarp();
        const int id = cand_id[r][lane];
        const float pv = cand_p[r][lane];
        const bool ok = (id >= 0 && id < NE) && (((in_set[id >> 5] >> (id & 31)) & 1u) != 0u);
        const unsigned mask = __ballot_sync(0xffffffffu, ok);
        const int rank = __popc(mask & below);
        const bool chosen = ok && (rank < TOPK);
        float sum_kept = chosen ? pv : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_kept = __fadd_rn(sum_kept, __shfl_xor_sync(0xffffffffu, sum_kept, off));
        float denom = (PARSEVAL && row_sum_topk[r] > 0.0f) ? row_sum_topk[r] : sum_kept;
        if (denom <= 0.0f) denom = 1.0f;
        if (chosen) {
            PICK[static_cast<long long>(r) * SLOTS + rank] = id;
            WTS[static_cast<long long>(r) * SLOTS + rank] = rbf(__fdiv_rn(pv, denom));
        }
    }
}
