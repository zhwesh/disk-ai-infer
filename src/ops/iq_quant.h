/**
 * IQ2/IQ4量化块的CPU反量化与CUDA GEMV。
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace iq {
void set_debug_q8(bool on);
int debug_q8(int* qx, int* qs, float* dx);
void debug_row(unsigned char* out);
void debug_qall(signed char* out);
void debug_dxall(float* out);
void debug_invall(float* out);

constexpr uint32_t kQ6KPaddedType = 114;   // 对齐后的Q6_K临时类型
constexpr size_t kQ6KPaddedBytes = 224;    // 对齐后每块字节数

/**
 * 将Q6_K块重排为224字节对齐布局
 * @param src 源数据
 * @param dst 目标显存
 * @param blocks 块数
 * @param stream 流
 */
void repack_q6k_padded(const void* src, void* dst, size_t blocks, cudaStream_t stream);


constexpr int kQK = 256;   // IQ2块元素数
constexpr int kQK4 = 32;   // IQ4_NL块元素数

/**
 * IQ2_XXS量化块。
 */
struct BlockIQ2XXS {
    uint16_t d;        // FP16缩放
    uint16_t qs[32];   // 码本索引与符号
};
static_assert(sizeof(BlockIQ2XXS) == 66, "block_iq2_xxs size");

/**
 * Q5_K量化块。
 */
struct BlockQ5K {
    uint16_t d;        // super-block缩放
    uint16_t dmin;     // super-block最小量缩放
    uint8_t scales[12];// 6位缩放与最小量
    uint8_t qh[32];    // 高位
    uint8_t qs[128];   // 低4位
};
static_assert(sizeof(BlockQ5K) == 176, "block_q5_K size");

/**
 * Q8_0量化块。
 */
struct BlockQ8_0 {
    uint16_t d;        // 缩放
    int8_t qs[32];     // 8位量化值
};
static_assert(sizeof(BlockQ8_0) == 34, "block_q8_0 size");

/**
 * IQ2_S量化块。
 */
struct BlockIQ2S {
    uint16_t d;        // FP16缩放
    uint8_t qs[64];    // 码本索引与符号
    uint8_t qh[8];     // 高位索引
    uint8_t scales[8]; // 4位缩放
};
static_assert(sizeof(BlockIQ2S) == 82, "block_iq2_s size");

/**
 * IQ2_XS量化块。
 */
struct BlockIQ2XS {
    uint16_t d;        // FP16缩放
    uint16_t qs[32];   // 码本索引与符号
    uint8_t scales[8]; // 4位缩放
};
static_assert(sizeof(BlockIQ2XS) == 74, "block_iq2_xs size");

/**
 * IQ3_XXS量化块。
 */
struct BlockIQ3XXS {
    uint16_t d;        // FP16缩放
    uint8_t qs[96];    // 码本索引与符号
};
static_assert(sizeof(BlockIQ3XXS) == 98, "block_iq3_xxs size");

/**
 * IQ3_S量化块。
 */
struct BlockIQ3S {
    uint16_t d;         // FP16缩放
    uint8_t qs[64];     // 码本索引
    uint8_t qh[8];      // 高位索引
    uint8_t signs[32];  // 符号位
    uint8_t scales[4];  // 4位缩放
};
static_assert(sizeof(BlockIQ3S) == 110, "block_iq3_s size");

/**
 * MXFP4量化块。
 */
struct BlockMXFP4 {
    uint8_t e;          // E8M0缩放
    uint8_t qs[16];     // 4位码值
};
static_assert(sizeof(BlockMXFP4) == 17, "block_mxfp4 size");

/**
 * Q6_K量化块。
 */
struct BlockQ6K {
    uint8_t ql[128];    // 低4位
    uint8_t qh[64];     // 高2位
    int8_t scales[16];  // 16组缩放
    uint16_t d;         // super-block缩放
};
static_assert(sizeof(BlockQ6K) == 210, "block_q6_K size");

/**
 * IQ1_S量化块。
 */
struct BlockIQ1S {
    uint16_t d;         // FP16缩放
    uint8_t qs[32];     // 网格索引低8位
    uint16_t qh[8];     // 高3位与符号
};
static_assert(sizeof(BlockIQ1S) == 50, "block_iq1_s size");

/**
 * IQ4_NL量化块。
 */
struct BlockIQ4NL {
    uint16_t d;        // FP16缩放
    uint8_t qs[16];    // 4位量化值
};
static_assert(sizeof(BlockIQ4NL) == 18, "block_iq4_nl size");

/**
 * 返回量化块元素数。
 */
int block_size(uint32_t type);

/**
 * 返回量化块字节数。
 */
size_t block_bytes(uint32_t type);

/**
 * 返回行字节数。
 */
size_t row_bytes(uint32_t type, int cols);

/**
 * CPU反量化。
 * @param type GGUF量化类型
 * @param src 量化块起始地址
 * @param dst 浮点输出
 * @param count 元素数，必须为块大小整数倍
 */
void dequantize_cpu(uint32_t type, const void* src, float* dst, int64_t count);

/**
 * 初始化CUDA码本常量。
 */
void init();

/**
 * CUDA GEMV。
 * @param type GGUF量化类型
 * @param weights 行主序量化矩阵
 * @param x 输入向量
 * @param y 输出向量
 * @param rows 行数
 * @param cols 列数
 * @param stream CUDA流
 */
void gemv(uint32_t type, const void* weights, const float* x, float* y,
          int rows, int cols, cudaStream_t stream = nullptr);

/**
 * 多专家CUDA矩阵向量乘。
 * @param type GGUF量化类型
 * @param weights 专家权重指针数组
 * @param xs 专家输入指针数组
 * @param y 输出，布局为[expert][rows]
 * @param rows 行数
 * @param cols 列数
 * @param count 专家数
 * @param stream CUDA流
 */
void gemv_experts(uint32_t type, const void* const* weights, const float* const* xs,
                  float* y, int rows, int cols, int count, cudaStream_t stream = nullptr);

/**
 * CUDA批量矩阵向量乘。
 * @param type GGUF量化类型
 * @param weights 行主序量化矩阵
 * @param x 批量输入，布局为[batch][cols]
 * @param y 批量输出，布局为[batch][rows]
 * @param rows 行数
 * @param cols 列数
 * @param batch 批量大小
 * @param stream CUDA流
 */
void gemm(uint32_t type, const void* weights, const float* x, float* y,
          int rows, int cols, int batch, cudaStream_t stream = nullptr);

}  // namespace iq
