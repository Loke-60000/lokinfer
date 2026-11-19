// Abliterates a writer's rows (cuda_ablate.zig): y0[r] -= sum_j lam[j] (R_j . y[r]) R_j by row r's identity who[r].
extern "C" __global__ void __launch_bounds__(256) fn_ablate_rows(float* __restrict__ y, long long row_stride,
                                                                 long long slice_stride, int slices,
                                                                 const int* __restrict__ who, const float* __restrict__ table,
                                                                 const int* __restrict__ meta, int stride, int kind, int layer,
                                                                 int d, const float* __restrict__ layer_table,
                                                                 const int* __restrict__ layer_map, int layers) {
    // identity 0 is the stock model; `meta` holds an identity's k and first layer, its table block R then the lams
    const int id = who[blockIdx.x];
    if (id == 0) return;
    const int k = meta[2 * (id - 1)];
    if (layer < meta[2 * (id - 1) + 1]) return;
    if (k == 0) {
        // k 0, per-layer: `layer_map` names this layer's [v | D | lam] (-1: none); the mixer's y -> D (y - lam (v.y) v)
        if (kind != 0) return;
        const int e = layer_map[static_cast<long long>(id - 1) * layers + layer];
        if (e < 0) return;
        const float* __restrict__ v = layer_table + static_cast<long long>(e) * (2 * d + 1);
        const float* __restrict__ D = v + d;
        float* row = y + static_cast<long long>(blockIdx.x) * row_stride;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            float x = row[i];
            for (int s = 1; s < slices; ++s) x = __fadd_rn(x, row[static_cast<long long>(s) * slice_stride + i]);
            acc = __fadd_rn(acc, __fmul_rn(v[i], x));
        }
        __shared__ float lpart[8];
        __shared__ float lcoef;
        const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
        if (lane == 0) lpart[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.0f;
            for (unsigned w = 0; w < blockDim.x / 32; ++w) s = __fadd_rn(s, lpart[w]);
            lcoef = __fmul_rn(s, v[2 * d]);
        }
        __syncthreads();
        // slice 0 takes y's whole change: y0 += D (y - lam (v . y) v) - y
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            float x = row[i];
            for (int s = 1; s < slices; ++s) x = __fadd_rn(x, row[static_cast<long long>(s) * slice_stride + i]);
            const float target = __fmul_rn(D[i], __fsub_rn(x, __fmul_rn(lcoef, v[i])));
            row[i] = __fadd_rn(row[i], __fsub_rn(target, x));
        }
        return;
    }
    const float* __restrict__ R = table + static_cast<long long>(id - 1) * stride;
    const float* __restrict__ lam = R + k * d + kind * k;
    float* row = y + static_cast<long long>(blockIdx.x) * row_stride;
    // y[r] is the slices' sum; the dots reduce in a fixed order (columns, warp tree, warps), whatever the batch
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = row[i];
        for (int s = 1; s < slices; ++s) v = __fadd_rn(v, row[static_cast<long long>(s) * slice_stride + i]);
        for (int j = 0; j < k; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(R[j * d + i], v));
    }
    __shared__ float part[4][8];
    __shared__ float coef[4];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int j = 0; j < k; ++j) {
        for (int o = 16; o > 0; o >>= 1) acc[j] = __fadd_rn(acc[j], __shfl_down_sync(0xffffffffu, acc[j], o));
        if (lane == 0) part[j][warp] = acc[j];
    }
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned>(k)) {
        float s = 0.0f;
        for (unsigned w = 0; w < blockDim.x / 32; ++w) s = __fadd_rn(s, part[threadIdx.x][w]);
        coef[threadIdx.x] = __fmul_rn(s, lam[threadIdx.x]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = row[i];
        for (int j = 0; j < k; ++j) v = __fsub_rn(v, __fmul_rn(coef[j], R[j * d + i]));
        row[i] = v;
    }
}
