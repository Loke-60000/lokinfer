// The _kv8 cache kernels over TF_FLASHNEXT_KV4's NVFP4 rows (cuda_kv4.zig): _kv8v4 fp8 keys (KV 2), _kv4 both (KV 3).
// Their names are the _kv8 kernels' with the suffix in place of _kv8 (cuda_glue.zig loads the engine's format's).
#pragma once

// Every argument, grid and block as the _kv8 kernel of the same name; KC and VC hold the format's rows.
#define FN_ATTN_KV4(S, KV)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(256)                                                                          \
        fn_attn_prep##S(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0, const float* __restrict__ QW,      \
                        const float* __restrict__ KW, const float* __restrict__ IW, const float* __restrict__ INV,            \
                        __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,        \
                        __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, \
                        int NI, int IHD, int HALF) {                                                                          \
        fn_attn_prep_body<false, KV>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, \
                                     0, 0, Pg{});                                                                              \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                          \
        fn_attn_prep_media##S(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,                               \
                              const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,        \
                              const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,                                    \
                              __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,                                  \
                              __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,      \
                              int NKV, int NI, int IHD, int HALF, const int* rope3, int n, int delta) {                        \
        fn_attn_prep_body<false, KV>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n, \
                                     delta, Pg{});                                                                             \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                          \
        fn_attn_prep_paged##S(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,                               \
                              const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,        \
                              const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,                                    \
                              __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,                                  \
                              __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,      \
                              int NKV, int NI, int IHD, int HALF, Pg pg) {                                                     \
        fn_attn_prep_body<true, KV>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr,  \
                                    0, 0, pg);                                                                                 \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                          \
        fn_attn_prep_media_paged##S(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,                         \
                                    const float* __restrict__ QW, const float* __restrict__ KW,                                \
                                    const float* __restrict__ IW, const float* __restrict__ INV,                               \
                                    __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,                             \
                                    __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,                            \
                                    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD,      \
                                    int HALF, const int* rope3, int n, int delta, Pg pg) {                                     \
        fn_attn_prep_body<true, KV>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n,  \
                                    delta, pg);                                                                                \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(128)                                                                          \
        fn_attn_chunks##S(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,                           \
                          const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,          \
                          float* __restrict__ PM, float* __restrict__ PL, const int* __restrict__ IDS,                         \
                          const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,     \
                          float SCALE, int IDW, int QSA) {                                                                     \
        attn_chunks<1, true, false, false, KV>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW,     \
                                               QSA);                                                                           \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(128)                                                                          \
        fn_attn_fused##S(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,                            \
                         const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,          \
                         const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, \
                         int G, int CH, float SCALE, int IDW, int QSA) {                                                       \
        attn_chunks<1, true, true, false, KV>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE,  \
                                              IDW, QSA);                                                                       \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(128)                                                                          \
        fn_attn_chunks_paged##S(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,                     \
                                const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,                            \
                                float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,                        \
                                const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,         \
                                int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA, Pg pg) {                 \
        attn_chunks<1, true, false, true, KV>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, \
                                              pg);                                                                             \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(128)                                                                          \
        fn_attn_fused_paged##S(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,                      \
                               const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,    \
                               const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,   \
                               int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg) {                                  \
        attn_chunks<1, true, true, true, KV>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE,   \
                                             IDW, QSA, pg);                                                                    \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                          \
        fn_attn_prep_lanes##S(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,                  \
                              const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,          \
                              const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,      \
                              __nv_bfloat16* __restrict__ IQ, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF) { \
        const int l = fn_lanes::lane(LI, blockIdx.x);                                                                          \
        fn_attn_prep_body<false, KV>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, fn_lanes::at(LP, l, 0),                   \
                                     fn_lanes::at(LP, l, 1), IQ, fn_lanes::at(LP, l, 2), eps, PW, NQ, NKV, NI, IHD, HALF,     \
                                     nullptr, 0, 0, Pg{});                                                                     \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(128)                                                                          \
        fn_attn_chunks_lanes##S(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,                \
                                const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM,                    \
                                float* __restrict__ PL, const int* __restrict__ IDS, const int* __restrict__ NKR,              \
                                const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,      \
                                int QSA) {                                                                                     \
        const int l = fn_lanes::lane(LI, blockIdx.x);                                                                          \
        attn_chunks<1, true, false, false, KV>(Q, fn_lanes::at(LP, l, 0), fn_lanes::at(LP, l, 1), fn_lanes::shift(LI, l), PO, \
                                               PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);                     \
    }

FN_ATTN_KV4(_kv8v4, 2)
FN_ATTN_KV4(_kv4, 3)
#undef FN_ATTN_KV4
