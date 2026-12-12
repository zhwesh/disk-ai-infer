/**
 * IQ2/IQ4量化块的CPU反量化与CUDA GEMV实现。
 */
#include "ops/iq_quant.h"
#include "ops/iq_tables.h"

#include <cuda_fp16.h>

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace iq {
namespace {

/**
 * FP16位模式转FP32。
 */
__host__ __device__ inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    union {
        uint32_t u;
        float f;
    } value;
    value.u = bits;
    return value.f;
}

/**
 * 读取小端32位。
 */
__host__ __device__ inline float e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

__host__ __device__ inline uint32_t load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

/**
 * 码本值。
 */
__host__ __device__ inline uint8_t grid_byte(uint64_t value, int index) {
    return static_cast<uint8_t>((value >> (8 * index)) & 0xffu);
}

/**
 * Q5_K的6位缩放与最小量解包。
 */
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequant_q5k_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockQ5K* block = reinterpret_cast<const BlockQ5K*>(src) + i;
        const float d = half_to_float(block->d);
        const float min = half_to_float(block->dmin);
        const uint8_t* ql = block->qs;
        const uint8_t* qh = block->qh;
        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0; j < kQK; j += 64) {
            uint8_t sc = 0;
            uint8_t m = 0;
            get_scale_min_k4(is + 0, block->scales, sc, m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, block->scales, sc, m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) {
                *dst++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *dst++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequant_q6k_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockQ6K* block = reinterpret_cast<const BlockQ6K*>(src) + i;
        const float d = half_to_float(block->d);
        const uint8_t* ql = block->ql;
        const uint8_t* qh = block->qh;
        const int8_t* sc = block->scales;
        for (int n = 0; n < kQK; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                dst[l + 0] = d * sc[is + 0] * q1;
                dst[l + 32] = d * sc[is + 2] * q2;
                dst[l + 64] = d * sc[is + 4] * q3;
                dst[l + 96] = d * sc[is + 6] * q4;
            }
            dst += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_iq1s_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockIQ1S* block = reinterpret_cast<const BlockIQ1S*>(src) + i;
        const float d = half_to_float(block->d);
        const uint8_t* qs = block->qs;
        const uint16_t* qh = block->qh;
        for (int ib = 0; ib < kQK / 32; ++ib) {
            const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
            const float delta = (qh[ib] & 0x8000) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const int index = qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8);
                const uint64_t grid = iq1s_grid[index];
                for (int j = 0; j < 8; ++j) {
                    *dst++ = dl * (static_cast<float>(static_cast<int8_t>(grid_byte(grid, j))) + delta);
                }
            }
            qs += 4;
        }
    }
}

void dequant_q8_0_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / 32;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockQ8_0* block = reinterpret_cast<const BlockQ8_0*>(src) + i;
        const float d = half_to_float(block->d);
        for (int j = 0; j < 32; ++j) {
            *dst++ = d * static_cast<float>(block->qs[j]);
        }
    }
}

void dequant_bf16_cpu(const uint8_t* src, float* dst, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        const uint16_t h = static_cast<uint16_t>(src[2 * i]) |
                           (static_cast<uint16_t>(src[2 * i + 1]) << 8);
        const uint32_t bits = static_cast<uint32_t>(h) << 16;
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        dst[i] = value;
    }
}

void dequant_iq2_xxs_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockIQ2XXS* block = reinterpret_cast<const BlockIQ2XXS*>(src) + i;
        const float d = half_to_float(block->d);
        for (int ib = 0; ib < kQK / 32; ++ib) {
            const uint8_t* q = reinterpret_cast<const uint8_t*>(block->qs + 4 * ib);
            const uint32_t aux0 = load_u32(q);
            const uint32_t aux1 = load_u32(q + 4);
            const float db = d * (0.5f + (aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t index = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xffu);
                const uint64_t grid = iq2xxs_grid[index];
                const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    const float sign = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    *dst++ = db * static_cast<float>(grid_byte(grid, j)) * sign;
                }
            }
        }
    }
}

void dequant_iq2_s_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockIQ2S* block = reinterpret_cast<const BlockIQ2S*>(src) + i;
        const float d = half_to_float(block->d);
        const uint8_t* qs = block->qs;
        const uint8_t* signs = block->qs + kQK / 8;
        for (int ib = 0; ib < kQK / 32; ++ib) {
            const float db0 = d * (0.5f + (block->scales[ib] & 0x0f)) * 0.25f;
            const float db1 = d * (0.5f + (block->scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t index = qs[l] |
                    ((static_cast<uint32_t>(block->qh[ib]) << (8 - 2 * l)) & 0x300u);
                const uint64_t grid = iq2s_grid[index];
                const float scale = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; ++j) {
                    const float sign = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    *dst++ = scale * static_cast<float>(grid_byte(grid, j)) * sign;
                }
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequant_iq2_xs_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockIQ2XS* block = reinterpret_cast<const BlockIQ2XS*>(src) + i;
        const float d = half_to_float(block->d);
        for (int ib = 0; ib < kQK / 32; ++ib) {
            const float db0 = d * (0.5f + (block->scales[ib] & 0x0f)) * 0.25f;
            const float db1 = d * (0.5f + (block->scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t q = block->qs[4 * ib + l];
                const uint64_t grid = iq2xs_grid[q & 511u];
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                const float scale = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; ++j) {
                    const float sign = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    *dst++ = scale * static_cast<float>(grid_byte(grid, j)) * sign;
                }
            }
        }
    }
}

void dequant_iq3_xxs_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockIQ3XXS* block = reinterpret_cast<const BlockIQ3XXS*>(src) + i;
        const float d = half_to_float(block->d);
        const uint8_t* scales_and_signs = block->qs + kQK / 4;
        for (int ib = 0; ib < kQK / 32; ++ib) {
            const uint32_t aux = load_u32(scales_and_signs + 4 * ib);
            const float db = d * (0.5f + (aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint64_t grid1 = iq3xxs_grid[block->qs[8 * ib + 2 * l]];
                const uint64_t grid2 = iq3xxs_grid[block->qs[8 * ib + 2 * l + 1]];
                float* out = dst;
                for (int j = 0; j < 4; ++j) {
                    const float sign0 = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    const float sign1 = (signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                    out[j] = db * static_cast<float>(grid_byte(grid1, j)) * sign0;
                    out[j + 4] = db * static_cast<float>(grid_byte(grid2, j)) * sign1;
                }
                dst += 8;
            }
        }
    }
}

void dequant_iq4_nl_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t blocks = count / kQK4;
    for (int64_t i = 0; i < blocks; ++i) {
        const BlockIQ4NL* block = reinterpret_cast<const BlockIQ4NL*>(src) + i;
        const float d = half_to_float(block->d);
        for (int j = 0; j < kQK4 / 2; ++j) {
            dst[j] = d * static_cast<float>(kvalues_iq4nl[block->qs[j] & 0x0f]);
            dst[j + kQK4 / 2] = d * static_cast<float>(kvalues_iq4nl[block->qs[j] >> 4]);
        }
        dst += kQK4;
    }
}

__constant__ uint64_t c_iq2xxs_grid[256];
__constant__ uint64_t c_iq2xs_grid[512];
__constant__ uint64_t c_iq2s_grid[1024];
__constant__ uint32_t c_iq3xxs_grid[256];
__constant__ uint64_t c_iq1s_grid[2048];
__constant__ uint8_t c_ksigns_iq2xs[128];
__constant__ uint8_t c_kmask_iq2xs[8];
__constant__ int8_t c_kvalues_iq4nl[16];
__constant__ uint32_t c_iq3s_grid[512];
__constant__ int8_t c_kvalues_fp4[16];

std::once_flag g_init;

__device__ int gQ8Act = 0;
__device__ int gDbgDump = 0;
__device__ int gDbgN = 0;
__device__ int gDbgQx[256];
__device__ int gDbgQs[256];
__device__ float gDbgDx = 0.0f;
__device__ uint8_t gDbgRow[160 * 34];
__device__ int8_t gDbgQAll[160 * 32];
__device__ float gDbgDxAll[160];
__device__ float gDbgInv[160];
__device__ int gQ8K = 1;

void copy_tables() {
    {
        const char* q8x = std::getenv("DSV41_Q8X");
        const int v = (q8x != nullptr && q8x[0] == '0') ? 0 : 1;
        cudaMemcpyToSymbol(gQ8Act, &v, sizeof(v));
        const char* q8k = std::getenv("DSV41_Q8K");
        const int vk = (q8k != nullptr && q8k[0] == '0') ? 0 : 1;
        cudaMemcpyToSymbol(gQ8K, &vk, sizeof(vk));
    }
    cudaError_t err = cudaMemcpyToSymbol(c_iq2xxs_grid, iq2xxs_grid, sizeof(iq2xxs_grid));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_iq2xs_grid, iq2xs_grid, sizeof(iq2xs_grid));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_iq2s_grid, iq2s_grid, sizeof(iq2s_grid));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_iq3xxs_grid, iq3xxs_grid, sizeof(iq3xxs_grid));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_iq1s_grid, iq1s_grid, sizeof(iq1s_grid));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_ksigns_iq2xs, ksigns_iq2xs, sizeof(ksigns_iq2xs));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_kmask_iq2xs, kmask_iq2xs, sizeof(kmask_iq2xs));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_kvalues_iq4nl, kvalues_iq4nl, sizeof(kvalues_iq4nl));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_iq3s_grid, iq3s_grid, sizeof(iq3s_grid));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyToSymbol(c_kvalues_fp4, kvalues_fp4, sizeof(kvalues_fp4));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyToSymbol失败: ") + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q,
    uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

template <int TYPE>
__device__ __forceinline__ float dot_block(const uint8_t* row, const float* x, int blockIndex);

__device__ __forceinline__ void q8_quantize_block(const float* xb, float* xq) {
    float amax = 0.0f;
    for (int j = 0; j < kQK; ++j) {
        const float ax = fabsf(xb[j]);
        amax = ax > amax ? ax : amax;
    }
    const float dx = amax / 127.0f;
    const float inv = dx > 0.0f ? 1.0f / dx : 0.0f;
    for (int j = 0; j < kQK; ++j) {
        xq[j] = rintf(xb[j] * inv) * dx;
    }
}

template <>
__device__ __forceinline__ float dot_block<16>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ2XXS* block = reinterpret_cast<const BlockIQ2XXS*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    float acc = 0.0f;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    for (int ib = 0; ib < kQK / 32; ++ib) {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(block->qs + 4 * ib);
        const uint32_t aux0 = load_u32(q);
        const uint32_t aux1 = load_u32(q + 4);
        const float db = d * (0.5f + (aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t index = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xffu);
            const uint64_t grid = c_iq2xxs_grid[index];
            const uint8_t signs = c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                const float sign = (signs & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
                acc += db * static_cast<float>(grid_byte(grid, j)) * sign * xb[ib * 32 + l * 8 + j];
            }
        }
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<17>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ2XS* block = reinterpret_cast<const BlockIQ2XS*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    float acc = 0.0f;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    for (int ib = 0; ib < kQK / 32; ++ib) {
        const float db0 = d * (0.5f + (block->scales[ib] & 0x0f)) * 0.25f;
        const float db1 = d * (0.5f + (block->scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = block->qs[4 * ib + l];
            const uint64_t grid = c_iq2xs_grid[q & 511u];
            const uint8_t signs = c_ksigns_iq2xs[q >> 9];
            const float scale = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const float sign = (signs & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
                acc += scale * static_cast<float>(grid_byte(grid, j)) * sign * xb[ib * 32 + l * 8 + j];
            }
        }
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<18>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ3XXS* block = reinterpret_cast<const BlockIQ3XXS*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    float acc = 0.0f;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    const uint8_t* scales_and_signs = block->qs + kQK / 4;
    for (int ib = 0; ib < kQK / 32; ++ib) {
        const uint32_t aux = load_u32(scales_and_signs + 4 * ib);
        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = c_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint64_t grid1 = c_iq3xxs_grid[block->qs[8 * ib + 2 * l]];
            const uint64_t grid2 = c_iq3xxs_grid[block->qs[8 * ib + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const float sign0 = (signs & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
                const float sign1 = (signs & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                const int off = ib * 32 + l * 8;
                acc += db * static_cast<float>(grid_byte(grid1, j)) * sign0 * xb[off + j];
                acc += db * static_cast<float>(grid_byte(grid2, j)) * sign1 * xb[off + j + 4];
            }
        }
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<22>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ2S* block = reinterpret_cast<const BlockIQ2S*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    float acc = 0.0f;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    const uint8_t* qs = block->qs;
    const uint8_t* signs = block->qs + kQK / 8;
    for (int ib = 0; ib < kQK / 32; ++ib) {
        const float db0 = d * (0.5f + (block->scales[ib] & 0x0f)) * 0.25f;
        const float db1 = d * (0.5f + (block->scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t index = qs[l] |
                ((static_cast<uint32_t>(block->qh[ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t grid = c_iq2s_grid[index];
            const float scale = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const float sign = (signs[l] & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
                acc += scale * static_cast<float>(grid_byte(grid, j)) * sign * xb[ib * 32 + l * 8 + j];
            }
        }
        qs += 4;
        signs += 4;
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<20>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ4NL* block = reinterpret_cast<const BlockIQ4NL*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    const float* xb = x + blockIndex * kQK4;
    float acc = 0.0f;
    for (int j = 0; j < kQK4 / 2; ++j) {
        acc += d * static_cast<float>(c_kvalues_iq4nl[block->qs[j] & 0x0f]) * xb[j];
        acc += d * static_cast<float>(c_kvalues_iq4nl[block->qs[j] >> 4]) * xb[j + kQK4 / 2];
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<14>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockQ6K* block = reinterpret_cast<const BlockQ6K*>(row) + blockIndex;
    const float dw = half_to_float(block->d);
    const float* xb = x + blockIndex * kQK;
    int8_t a[kQK];
    const uint8_t* ql = block->ql;
    const uint8_t* qh = block->qh;
    for (int n = 0; n < kQK; n += 128) {
        for (int l = 0; l < 32; ++l) {
            a[n + l + 0] = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            a[n + l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            a[n + l + 64] = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            a[n + l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        }
        ql += 64;
        qh += 32;
    }
    if (gQ8Act != 0 && gQ8K != 0) {
        float max = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) {
            const float ax = fabsf(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax == 0.0f) {
            return 0.0f;
        }
        const float iscale = -127.0f / max;
        const float dq = -max / 127.0f;
        int qx[kQK];
        for (int j = 0; j < kQK; ++j) {
            const float v = rintf(iscale * xb[j]);
            qx[j] = static_cast<int>(v > 127.0f ? 127.0f : v);
        }
        int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int8_t* sc = block->scales;
        int is = 0;
        int base = 0;
        for (int j = 0; j < kQK / 16; ++j) {
            const int scale = sc[is++];
            for (int l = 0; l < 8; ++l) {
                aux32[l] += scale * (qx[base + l] * a[base + l]);
            }
            for (int l = 0; l < 8; ++l) {
                aux32[l] += scale * (qx[base + 8 + l] * a[base + 8 + l]);
            }
            base += 16;
        }
        const float d = dw * dq;
        float sumf = 0.0f;
        for (int l = 0; l < 8; ++l) {
            sumf += d * static_cast<float>(aux32[l]);
        }
        return sumf;
    }
    float acc = 0.0f;
    for (int n = 0; n < kQK; ++n) {
        acc += dw * static_cast<float>(block->scales[n / 16]) * static_cast<float>(a[n]) * xb[n];
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<114>(const uint8_t* row, const float* x, int blockIndex) {
    const uint8_t* base = row + static_cast<size_t>(blockIndex) * kQ6KPaddedBytes;
    const float d = half_to_float(*reinterpret_cast<const uint16_t*>(base + 208));
    union U128 { uint4 v; uint8_t b[16]; };
    U128 q[8];
    U128 h[4];
    int8_t sc[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i].v = *reinterpret_cast<const uint4*>(base + i * 16);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[i].v = *reinterpret_cast<const uint4*>(base + 128 + i * 16);
    }
    *reinterpret_cast<int4*>(sc) = *reinterpret_cast<const int4*>(base + 192);
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0 && gQ8K != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    float acc = 0.0f;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int qw0 = n * 4 + l / 16;
            const int qw1 = n * 4 + 2 + l / 16;
            const int hw = n * 2 + l / 16;
            const int lb = l % 16;
            const int q1 = (static_cast<int>(q[qw0].b[lb] & 0xF) | (((h[hw].b[lb] >> 0) & 3) << 4)) - 32;
            const int q2 = (static_cast<int>(q[qw1].b[lb] & 0xF) | (((h[hw].b[lb] >> 2) & 3) << 4)) - 32;
            const int q3 = (static_cast<int>(q[qw0].b[lb] >> 4) | (((h[hw].b[lb] >> 4) & 3) << 4)) - 32;
            const int q4 = (static_cast<int>(q[qw1].b[lb] >> 4) | (((h[hw].b[lb] >> 6) & 3) << 4)) - 32;
            const float* xn = xb + n * 128;
            acc += d * static_cast<float>(sc[n * 8 + is + 0]) * q1 * xn[l + 0];
            acc += d * static_cast<float>(sc[n * 8 + is + 2]) * q2 * xn[l + 32];
            acc += d * static_cast<float>(sc[n * 8 + is + 4]) * q3 * xn[l + 64];
            acc += d * static_cast<float>(sc[n * 8 + is + 6]) * q4 * xn[l + 96];
        }
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<19>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ1S* block = reinterpret_cast<const BlockIQ1S*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    const uint8_t* qs = block->qs;
    const uint16_t* qh = block->qh;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    float acc = 0.0f;
    for (int ib = 0; ib < kQK / 32; ++ib) {
        const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        const float delta = (qh[ib] & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const int index = qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8);
            const uint64_t grid = c_iq1s_grid[index];
            for (int j = 0; j < 8; ++j) {
                const float w = dl * (static_cast<float>(static_cast<int8_t>(grid_byte(grid, j))) + delta);
                acc += w * xb[ib * 32 + l * 8 + j];
            }
        }
        qs += 4;
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<21>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockIQ3S* block = reinterpret_cast<const BlockIQ3S*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    const uint8_t* qs = block->qs;
    const uint8_t* qh = block->qh;
    const uint8_t* signs = block->signs;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    float acc = 0.0f;
    for (int ib32 = 0; ib32 < kQK / 32; ib32 += 2) {
        const float db1 = d * (1.0f + 2.0f * static_cast<float>(block->scales[ib32 / 2] & 0xF));
        const float db2 = d * (1.0f + 2.0f * static_cast<float>(block->scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = c_iq3s_grid[qs[2 * l] | ((qh[0] << (8 - 2 * l)) & 256)];
            const uint32_t g2 = c_iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
            for (int j = 0; j < 4; ++j) {
                const float s1 = (signs[l] & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
                const float s2 = (signs[l] & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                acc += db1 * static_cast<float>((g1 >> (8 * j)) & 0xFF) * s1 * xb[l * 8 + j];
                acc += db1 * static_cast<float>((g2 >> (8 * j)) & 0xFF) * s2 * xb[l * 8 + j + 4];
            }
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = c_iq3s_grid[qs[2 * l] | ((qh[1] << (8 - 2 * l)) & 256)];
            const uint32_t g2 = c_iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
            for (int j = 0; j < 4; ++j) {
                const float s1 = (signs[l] & c_kmask_iq2xs[j]) ? -1.0f : 1.0f;
                const float s2 = (signs[l] & c_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                acc += db2 * static_cast<float>((g1 >> (8 * j)) & 0xFF) * s1 * xb[32 + l * 8 + j];
                acc += db2 * static_cast<float>((g2 >> (8 * j)) & 0xFF) * s2 * xb[32 + l * 8 + j + 4];
            }
        }
        qs += 8;
        signs += 4;
        qh += 2;
        xb += 64;
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<39>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockMXFP4* block = reinterpret_cast<const BlockMXFP4*>(row) + blockIndex;
    const float d = e8m0_to_fp32_half(block->e);
    const float* xb = x + blockIndex * 32;
    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        acc += static_cast<float>(c_kvalues_fp4[block->qs[j] & 0xF]) * d * xb[j];
        acc += static_cast<float>(c_kvalues_fp4[block->qs[j] >> 4]) * d * xb[j + 16];
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<13>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockQ5K* block = reinterpret_cast<const BlockQ5K*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    const float min = half_to_float(block->dmin);
    const uint8_t* ql = block->qs;
    const uint8_t* qh = block->qh;
    const float* xb = x + blockIndex * kQK;
    float xq[kQK];
    if (gQ8Act != 0) {
        q8_quantize_block(xb, xq);
        xb = xq;
    }
    int is = 0;
    uint8_t u1 = 1;
    uint8_t u2 = 2;
    float acc = 0.0f;
    for (int j = 0; j < kQK; j += 64) {
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4_dev(is + 0, block->scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4_dev(is + 1, block->scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) {
            acc += (d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1) * xb[j + l];
        }
        for (int l = 0; l < 32; ++l) {
            acc += (d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2) * xb[j + 32 + l];
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_block<8>(const uint8_t* row, const float* x, int blockIndex) {
    const BlockQ8_0* block = reinterpret_cast<const BlockQ8_0*>(row) + blockIndex;
    const float d = half_to_float(block->d);
    const float* xb = x + blockIndex * 32;
    if (gQ8Act != 0) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float ax = fabsf(xb[j]);
            amax = ax > amax ? ax : amax;
        }
        if (amax == 0.0f) {
            return 0.0f;
        }
        const float dx = amax / 127.0f;
        const float inv = amax > 0.0f ? static_cast<float>(127.0 / static_cast<double>(amax)) : 0.0f;
        int isum = 0;
        int slot = -1;
        if (gDbgDump != 0 && blockIndex == 0) {
            slot = atomicAdd(&gDbgN, 1);
            if (slot == 0) {
                gDbgDx = dx;
            }
        }
        for (int j = 0; j < 32; ++j) {
            const float v = rintf(xb[j] * inv);
            const int q = static_cast<int>(v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v));
            if (slot >= 0 && slot < 8) {
                gDbgQx[slot * 32 + j] = q;
                gDbgQs[slot * 32 + j] = static_cast<int>(block->qs[j]);
            }
            isum += q * static_cast<int>(block->qs[j]);
        }
        const __half dxh = __float2half_rn(dx);
        return d * __half2float(dxh) * static_cast<float>(isum);
    }
    float acc = 0.0f;
    for (int j = 0; j < 32; ++j) {
        acc += d * static_cast<float>(block->qs[j]) * xb[j];
    }
    return acc;
}

constexpr int kGemvWarps = 4;   // 每个block的warp数

/**
 * warp内归约求和
 * @param v 线程局部值
 * @returns lane0为归约结果，其余lane为部分和
 */
__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

/**
 * 每warp一行，lane按block步进累加点积
 * @param weights 量化权重
 * @param x 输入向量
 * @param y 输出向量
 * @param rows 行数
 * @param cols 列数
 * @returns 无
 */
__host__ __device__ constexpr int block_bytes_const(int t) {
    return t == 114 ? 224 :
           t == 39 ? 17 :
           t == 21 ? 110 :
           t == 16 ? 66 :
           t == 17 ? 74 :
           t == 18 ? 98 :
           t == 22 ? 82 :
           t == 13 ? 176 :
           t == 14 ? 210 :
           t == 19 ? 50 :
           t == 8 ? 34 : 18;
}

template <uint32_t TYPE, int R>
__global__ void gemv_packed_kernel(const uint8_t* weights, const float* x, float* y,
                                   int rows, int cols) {
    constexpr int kBlock = (TYPE == 20 || TYPE == 39) ? kQK4 : ((TYPE == 8) ? 32 : kQK);
    constexpr int kBytes = block_bytes_const(TYPE);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks = cols / kBlock;
    __shared__ float sh[128];
    const int base = blockIdx.x * (R * (blockDim.x >> 5)) + warp * R;
    float acc = 0.0f;
    if (lane < R * blocks) {
        const int localRow = lane / blocks;
        const int b = lane % blocks;
        const int row = base + localRow;
        if (row < rows) {
            const uint8_t* rowPtr =
                weights + static_cast<size_t>(row) * blocks * kBytes;
            acc = dot_block<TYPE>(rowPtr, x, b);
        }
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    if (lane < R) {
        const int row = base + lane;
        if (row < rows) {
            float sum = 0.0f;
            for (int k = 0; k < blocks; ++k) {
                sum += sh[warp * 32 + lane * blocks + k];
            }
            y[row] = sum;
        }
    }
}

template <int TYPE>
__global__ void gemv_warp_kernel(const uint8_t* weights, const float* x, float* y,
                                 int rows, int cols) {
    constexpr int kBlock = (TYPE == 20 || TYPE == 39) ? kQK4 : ((TYPE == 8) ? 32 : kQK);
    constexpr int kBytes = block_bytes_const(TYPE);
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) {
        return;
    }
    const int blocks = cols / kBlock;
    const uint8_t* rowPtr = weights + static_cast<size_t>(row) * blocks * kBytes;

    if (TYPE == 8 && gDbgDump != 0 && row == 0 && blocks <= 160) {
        for (int b = lane; b < blocks; b += 32) {
            const float* xb = x + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float ax = fabsf(xb[j]);
                amax = ax > amax ? ax : amax;
            }
            const float dx = amax / 127.0f;
            const float inv = amax > 0.0f ? static_cast<float>(127.0 / static_cast<double>(amax)) : 0.0f;
            gDbgDxAll[b] = dx;
            gDbgInv[b] = inv;
            for (int j = 0; j < 32; ++j) {
                const float v = rintf(xb[j] * inv);
                const int q = static_cast<int>(v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v));
                gDbgQAll[b * 32 + j] = static_cast<int8_t>(q);
            }
        }
    }
    if (TYPE == 8 && gDbgDump != 0 && row == 0 && blocks <= 160) {
        for (int b = lane; b < blocks; b += 32) {
            for (int k = 0; k < 34; ++k) {
                gDbgRow[b * 34 + k] = rowPtr[b * 34 + k];
            }
        }
    }
    double acc = 0.0;
    for (int b = lane; b < blocks; b += 32) {
        acc += dot_block<TYPE>(rowPtr, x, b);
    }
    acc = warp_sum_d(acc);
    if (lane == 0) {
        y[row] = static_cast<float>(acc);
    }
}

/**
 * 每warp一行、每专家一个grid.y的多专家GEMV
 * @param weights 各专家量化权重指针
 * @param xs 各专家输入向量指针
 * @param y 输出
 * @param rows 行数
 * @param cols 列数
 * @returns 无
 */
template <int TYPE>
__global__ void gemv_experts_warp_kernel(const uint8_t* const* weights,
                                         const float* const* xs, float* y,
                                         int rows, int cols) {
    constexpr int kBlock = (TYPE == 20 || TYPE == 39) ? kQK4 : ((TYPE == 8) ? 32 : kQK);
    constexpr int kBytes = block_bytes_const(TYPE);
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) {
        return;
    }
    const int expert = blockIdx.y;
    const int blocks = cols / kBlock;
    const uint8_t* rowPtr = weights[expert] + static_cast<size_t>(row) * blocks * kBytes;
    const float* xb = xs[expert];
    float acc = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        acc += dot_block<TYPE>(rowPtr, xb, b);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(expert) * rows + row] = acc;
    }
}

/**
 * 每warp一行、每batch一个grid.y的批GEMV
 * @param weights 量化权重
 * @param x 批量输入向量
 * @param y 输出
 * @param rows 行数
 * @param cols 列数
 * @returns 无
 */
template <int TYPE>
__global__ void gemm_warp_kernel(const uint8_t* weights, const float* x, float* y,
                                 int rows, int cols) {
    constexpr int kBlock = (TYPE == 20 || TYPE == 39) ? kQK4 : ((TYPE == 8) ? 32 : kQK);
    constexpr int kBytes = block_bytes_const(TYPE);
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) {
        return;
    }
    const int batch = blockIdx.y;
    const int blocks = cols / kBlock;
    const uint8_t* rowPtr = weights + static_cast<size_t>(row) * blocks * kBytes;
    const float* xb = x + static_cast<size_t>(batch) * cols;
    float acc = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        acc += dot_block<TYPE>(rowPtr, xb, b);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(batch) * rows + row] = acc;
    }
}

}  // namespace

int block_size(uint32_t type) {
    if (type == 0 || type == 30) {
        return 1;
    }
    if (type == 8) {
        return 32;
    }
    if (type == 13 || type == 14 || type == 19 || type == 114) {
        return kQK;
    }
    if (type == 16 || type == 17 || type == 18 || type == 22) {
        return kQK;
    }
    if (type == 20) {
        return kQK4;
    }
    if (type == 21) {
        return kQK;
    }
    if (type == 39) {
        return 32;
    }
    throw std::runtime_error("不支持的量化类型: " + std::to_string(type));
}

size_t block_bytes(uint32_t type) {
    if (type == 0) {
        return 4;
    }
    if (type == 30) {
        return 2;
    }
    if (type == 8) {
        return sizeof(BlockQ8_0);
    }
    if (type == 13) {
        return sizeof(BlockQ5K);
    }
    if (type == 14) {
        return sizeof(BlockQ6K);
    }
    if (type == 114) {
        return kQ6KPaddedBytes;
    }
    if (type == 19) {
        return sizeof(BlockIQ1S);
    }
    if (type == 16) {
        return sizeof(BlockIQ2XXS);
    }
    if (type == 17) {
        return sizeof(BlockIQ2XS);
    }
    if (type == 18) {
        return sizeof(BlockIQ3XXS);
    }
    if (type == 22) {
        return sizeof(BlockIQ2S);
    }
    if (type == 20) {
        return sizeof(BlockIQ4NL);
    }
    if (type == 21) {
        return sizeof(BlockIQ3S);
    }
    if (type == 39) {
        return sizeof(BlockMXFP4);
    }
    throw std::runtime_error("不支持的IQ量化类型: " + std::to_string(type));
}

size_t row_bytes(uint32_t type, int cols) {
    const int bs = block_size(type);
    if (cols <= 0 || cols % bs != 0) {
        throw std::runtime_error("量化行宽非法");
    }
    return static_cast<size_t>(cols / bs) * block_bytes(type);
}

void dequant_iq3s_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t nb = count / kQK;
    const BlockIQ3S* blocks = reinterpret_cast<const BlockIQ3S*>(src);
    for (int64_t i = 0; i < nb; ++i) {
        const BlockIQ3S& b = blocks[i];
        const float d = half_to_float(b.d);
        const uint8_t* qs = b.qs;
        const uint8_t* qh = b.qh;
        const uint8_t* signs = b.signs;
        for (int ib32 = 0; ib32 < kQK / 32; ib32 += 2) {
            const float db1 = d * (1.0f + 2.0f * static_cast<float>(b.scales[ib32 / 2] & 0xF));
            const float db2 = d * (1.0f + 2.0f * static_cast<float>(b.scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = iq3s_grid[qs[2 * l] | ((qh[0] << (8 - 2 * l)) & 256)];
                const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; ++j) {
                    const float s1 = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    const float s2 = (signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                    dst[ib32 * 32 + l * 8 + j] = db1 * static_cast<float>((g1 >> (8 * j)) & 0xFF) * s1;
                    dst[ib32 * 32 + l * 8 + j + 4] = db1 * static_cast<float>((g2 >> (8 * j)) & 0xFF) * s2;
                }
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = iq3s_grid[qs[2 * l] | ((qh[1] << (8 - 2 * l)) & 256)];
                const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; ++j) {
                    const float s1 = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    const float s2 = (signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                    dst[(ib32 + 1) * 32 + l * 8 + j] = db2 * static_cast<float>((g1 >> (8 * j)) & 0xFF) * s1;
                    dst[(ib32 + 1) * 32 + l * 8 + j + 4] = db2 * static_cast<float>((g2 >> (8 * j)) & 0xFF) * s2;
                }
            }
            qs += 8;
            signs += 4;
            qh += 2;
        }
        dst += kQK;
    }
}

void dequant_mxfp4_cpu(const uint8_t* src, float* dst, int64_t count) {
    const int64_t nb = count / 32;
    const BlockMXFP4* blocks = reinterpret_cast<const BlockMXFP4*>(src);
    for (int64_t i = 0; i < nb; ++i) {
        const BlockMXFP4& b = blocks[i];
        const float d = e8m0_to_fp32_half(b.e);
        for (int j = 0; j < 16; ++j) {
            dst[j] = static_cast<float>(kvalues_fp4[b.qs[j] & 0xF]) * d;
            dst[j + 16] = static_cast<float>(kvalues_fp4[b.qs[j] >> 4]) * d;
        }
        dst += 32;
    }
}

void dequantize_cpu(uint32_t type, const void* src, float* dst, int64_t count) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    if (type == 0) {
        std::memcpy(dst, src, static_cast<size_t>(count) * sizeof(float));
        return;
    }
    if (type == 30) {
        dequant_bf16_cpu(p, dst, count);
        return;
    }
    if (type == 8) {
        if (count % 32 != 0) {
            throw std::runtime_error("Q8_0元素数非法");
        }
        dequant_q8_0_cpu(p, dst, count);
        return;
    }
    if (type == 13) {
        if (count % kQK != 0) {
            throw std::runtime_error("Q5_K元素数非法");
        }
        dequant_q5k_cpu(p, dst, count);
        return;
    }
    if (type == 14) {
        if (count % kQK != 0) {
            throw std::runtime_error("Q6_K元素数非法");
        }
        dequant_q6k_cpu(p, dst, count);
        return;
    }
    if (type == 19) {
        if (count % kQK != 0) {
            throw std::runtime_error("IQ1_S元素数非法");
        }
        dequant_iq1s_cpu(p, dst, count);
        return;
    }
    if (type == 16) {
        if (count % kQK != 0) {
            throw std::runtime_error("IQ2_XXS元素数非法");
        }
        dequant_iq2_xxs_cpu(p, dst, count);
        return;
    }
    if (type == 17) {
        if (count % kQK != 0) {
            throw std::runtime_error("IQ2_XS元素数非法");
        }
        dequant_iq2_xs_cpu(p, dst, count);
        return;
    }
    if (type == 18) {
        if (count % kQK != 0) {
            throw std::runtime_error("IQ3_XXS元素数非法");
        }
        dequant_iq3_xxs_cpu(p, dst, count);
        return;
    }
    if (type == 22) {
        if (count % kQK != 0) {
            throw std::runtime_error("IQ2_S元素数非法");
        }
        dequant_iq2_s_cpu(p, dst, count);
        return;
    }
    if (type == 20) {
        if (count % kQK4 != 0) {
            throw std::runtime_error("IQ4_NL元素数非法");
        }
        dequant_iq4_nl_cpu(p, dst, count);
        return;
    }
    if (type == 21) {
        if (count % kQK != 0) {
            throw std::runtime_error("IQ3_S元素数非法");
        }
        dequant_iq3s_cpu(p, dst, count);
        return;
    }
    if (type == 39) {
        if (count % 32 != 0) {
            throw std::runtime_error("MXFP4元素数非法");
        }
        dequant_mxfp4_cpu(p, dst, count);
        return;
    }
    throw std::runtime_error("不支持的IQ量化类型: " + std::to_string(type));
}

void init() {
    std::call_once(g_init, copy_tables);
}

void repack_q6k_padded(const void* src, void* dst, size_t blocks, cudaStream_t stream) {
    if (blocks == 0) {
        return;
    }
    const cudaError_t err = cudaMemcpy2DAsync(
        dst, kQ6KPaddedBytes, src, sizeof(BlockQ6K), sizeof(BlockQ6K), blocks,
        cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Q6_K重排失败: ") + cudaGetErrorString(err));
    }
}

void gemv(uint32_t type, const void* weights, const float* x, float* y,
          int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    init();
    const uint8_t* w = static_cast<const uint8_t*>(weights);
    const int threads = 32 * kGemvWarps;
    const int elemBlock = (type == 8 || type == 20 || type == 39) ? 32 : kQK;
    const int packedBlocks = (cols % elemBlock == 0) ? cols / elemBlock : 0;
    const bool packedType = (type == 114 || type == 14 || type == 13 || type == 19 ||
                             type == 21 || type == 22);
    if (packedType && packedBlocks > 0 && packedBlocks * 6 <= 32) {
        const int packedRows = 6 * kGemvWarps;
        const dim3 pblocks((rows + packedRows - 1) / packedRows);
#define LAUNCH_PACKED(T) \
        gemv_packed_kernel<T, 6><<<pblocks, threads, 0, stream>>>( \
            static_cast<const uint8_t*>(weights), x, y, rows, cols)
        if (type == 114) { LAUNCH_PACKED(114); }
        else if (type == 14) { LAUNCH_PACKED(14); }
        else if (type == 13) { LAUNCH_PACKED(13); }
        else if (type == 8) { LAUNCH_PACKED(8); }
        else if (type == 19) { LAUNCH_PACKED(19); }
        else if (type == 21) { LAUNCH_PACKED(21); }
        else { LAUNCH_PACKED(22); }
#undef LAUNCH_PACKED
        cudaError_t perr = cudaGetLastError();
        if (perr != cudaSuccess) {
            throw std::runtime_error(std::string("IQ GEMV启动失败: ") + cudaGetErrorString(perr));
        }
        return;
    }
    const int rowsPerBlock = kGemvWarps;
    const int blocks = (rows + rowsPerBlock - 1) / rowsPerBlock;
    const int kBlk = (type == 8 || type == 20 || type == 39) ? 32 : kQK;
    const size_t smem = 0;
    cudaError_t err = cudaSuccess;
    if (type == 16) {
        gemv_warp_kernel<16><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 17) {
        gemv_warp_kernel<17><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 18) {
        gemv_warp_kernel<18><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 22) {
        gemv_warp_kernel<22><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 13) {
        gemv_warp_kernel<13><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 14) {
        gemv_warp_kernel<14><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 114) {
        gemv_warp_kernel<114><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 19) {
        gemv_warp_kernel<19><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 8) {
        gemv_warp_kernel<8><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 21) {
        gemv_warp_kernel<21><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 39) {
        gemv_warp_kernel<39><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 20) {
        gemv_warp_kernel<20><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else {
        throw std::runtime_error("不支持的IQ量化类型: " + std::to_string(type));
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("IQ GEMV启动失败: ") + cudaGetErrorString(err));
    }
}

void gemv_experts(uint32_t type, const void* const* weights, const float* const* xs,
                  float* y, int rows, int cols, int count, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || count <= 0) {
        return;
    }
    init();
    std::vector<const uint8_t*> w(count);
    std::vector<const float*> x(count);
    for (int i = 0; i < count; ++i) {
        w[i] = static_cast<const uint8_t*>(weights[i]);
        x[i] = xs[i];
    }
    struct ExpertScratch {
        const uint8_t** wDev = nullptr;
        const float** xDev = nullptr;
        int cap = 0;
    };
    static ExpertScratch scratch;
    if (scratch.cap < count) {
        cudaFree(scratch.wDev);
        cudaFree(scratch.xDev);
        scratch.wDev = nullptr;
        scratch.xDev = nullptr;
        if (cudaMalloc(&scratch.wDev, sizeof(const uint8_t*) * count) != cudaSuccess ||
            cudaMalloc(&scratch.xDev, sizeof(const float*) * count) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(scratch.wDev);
            cudaFree(scratch.xDev);
            scratch = ExpertScratch{};
            throw std::runtime_error("IQ多专家GEMV参数分配失败");
        }
        scratch.cap = count;
    }
    const uint8_t** wDev = scratch.wDev;
    const float** xDev = scratch.xDev;
    float* yDev = y;
    cudaMemcpy(wDev, w.data(), sizeof(const uint8_t*) * count, cudaMemcpyHostToDevice);
    cudaMemcpy(xDev, x.data(), sizeof(const float*) * count, cudaMemcpyHostToDevice);
    const int threads = 32 * kGemvWarps;
    const dim3 blocks((rows + kGemvWarps - 1) / kGemvWarps, count);
    cudaError_t err = cudaSuccess;
    if (type == 16) {
        gemv_experts_warp_kernel<16><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 17) {
        gemv_experts_warp_kernel<17><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 18) {
        gemv_experts_warp_kernel<18><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 22) {
        gemv_experts_warp_kernel<22><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 13) {
        gemv_experts_warp_kernel<13><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 14) {
        gemv_experts_warp_kernel<14><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 19) {
        gemv_experts_warp_kernel<19><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 8) {
        gemv_experts_warp_kernel<8><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 21) {
        gemv_experts_warp_kernel<21><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 39) {
        gemv_experts_warp_kernel<39><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else if (type == 20) {
        gemv_experts_warp_kernel<20><<<blocks, threads, 0, stream>>>(wDev, xDev, yDev, rows, cols);
    } else {
        throw std::runtime_error("不支持的IQ量化类型: " + std::to_string(type));
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("IQ多专家GEMV启动失败: ") + cudaGetErrorString(err));
    }
}

void gemm(uint32_t type, const void* weights, const float* x, float* y,
          int rows, int cols, int batch, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || batch <= 0) {
        return;
    }
    init();
    const uint8_t* w = static_cast<const uint8_t*>(weights);
    const int threads = 32 * kGemvWarps;
    const dim3 blocks((rows + kGemvWarps - 1) / kGemvWarps, batch);
    cudaError_t err = cudaSuccess;
    if (type == 16) {
        gemm_warp_kernel<16><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 17) {
        gemm_warp_kernel<17><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 18) {
        gemm_warp_kernel<18><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 22) {
        gemm_warp_kernel<22><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 13) {
        gemm_warp_kernel<13><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 14) {
        gemm_warp_kernel<14><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 19) {
        gemm_warp_kernel<19><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 8) {
        gemm_warp_kernel<8><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 21) {
        gemm_warp_kernel<21><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 39) {
        gemm_warp_kernel<39><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else if (type == 20) {
        gemm_warp_kernel<20><<<blocks, threads, 0, stream>>>(w, x, y, rows, cols);
    } else {
        throw std::runtime_error("不支持的IQ量化类型: " + std::to_string(type));
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("IQ GEMM启动失败: ") + cudaGetErrorString(err));
    }
}

}  // namespace iq

void iq::set_debug_q8(bool on) {
    const int v = on ? 1 : 0;
    const int zero = 0;
    cudaMemcpyToSymbol(gDbgDump, &v, sizeof(v));
    cudaMemcpyToSymbol(gDbgN, &zero, sizeof(zero));
}

int iq::debug_q8(int* qx, int* qs, float* dx) {
    cudaMemcpyFromSymbol(qx, gDbgQx, 8 * 32 * sizeof(int));
    cudaMemcpyFromSymbol(qs, gDbgQs, 8 * 32 * sizeof(int));
    int n = 0;
    cudaMemcpyFromSymbol(&n, gDbgN, sizeof(n));
    cudaMemcpyFromSymbol(dx, gDbgDx, sizeof(float));
    return n;
}

void iq::debug_row(unsigned char* out) {
    cudaMemcpyFromSymbol(out, gDbgRow, 160 * 34);
}

void iq::debug_qall(signed char* out) {
    cudaMemcpyFromSymbol(out, gDbgQAll, 160 * 32);
}

void iq::debug_dxall(float* out) {
    cudaMemcpyFromSymbol(out, gDbgDxAll, 160 * sizeof(float));
}

void iq::debug_invall(float* out) {
    cudaMemcpyFromSymbol(out, gDbgInv, 160 * sizeof(float));
}
