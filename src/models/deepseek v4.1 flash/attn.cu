/**
 * V4.1单查询头注意力CUDA实现。
 */
#include "models/deepseek v4.1 flash/attn.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace dsv41 {
namespace {

__device__ float block_sum(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
        }
        __syncthreads();
    }
    return red[0];
}

__global__ void attention_kernel(const float* q, const float* keys, int nRaw,
                                 const float* comp, int nComp, const float* sinks,
                                 int headDim, float* out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = nRaw + nComp;
    extern __shared__ float sh[];
    float* score = sh;
    float* red = sh + n;
    const float scale = rsqrtf(static_cast<float>(headDim));
    const float* qh = q + static_cast<size_t>(h) * headDim;

    for (int t = 0; t < nRaw; ++t) {
        float dot = 0.0f;
        const float* kh = keys + static_cast<size_t>(t) * headDim;
        for (int d = tid; d < headDim; d += blockDim.x) {
            dot += qh[d] * kh[d];
        }
        const float s = block_sum(dot, red);
        if (tid == 0) {
            score[t] = s * scale;
        }
        __syncthreads();
    }
    for (int t = 0; t < nComp; ++t) {
        float dot = 0.0f;
        const float* kh = comp + static_cast<size_t>(t) * headDim;
        for (int d = tid; d < headDim; d += blockDim.x) {
            dot += qh[d] * kh[d];
        }
        const float s = block_sum(dot, red);
        if (tid == 0) {
            score[nRaw + t] = s * scale;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float m = sinks[h];
        for (int t = 0; t < n; ++t) {
            m = fmaxf(m, score[t]);
        }
        float den = expf(sinks[h] - m);
        for (int t = 0; t < n; ++t) {
            score[t] = expf(score[t] - m);
            den += score[t];
        }
        const float inv = 1.0f / den;
        for (int t = 0; t < n; ++t) {
            score[t] *= inv;
        }
    }
    __syncthreads();

    for (int d = tid; d < headDim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < nRaw; ++t) {
            acc += score[t] * keys[static_cast<size_t>(t) * headDim + d];
        }
        for (int t = 0; t < nComp; ++t) {
            acc += score[nRaw + t] * comp[static_cast<size_t>(t) * headDim + d];
        }
        out[static_cast<size_t>(h) * headDim + d] = acc;
    }
}

}  // namespace

void attention_launch(const float* q, const float* keys, int nRaw,
                      const float* comp, int nComp, const float* sinks,
                      int heads, int headDim, float* out, cudaStream_t stream) {
    if (heads <= 0 || headDim <= 0) {
        throw std::runtime_error("注意力参数非法");
    }
    const int n = nRaw + nComp;
    const size_t shared = static_cast<size_t>(n + 256) * sizeof(float);
    attention_kernel<<<heads, 256, shared, stream>>>(
        q, keys, nRaw, comp, nComp, sinks, headDim, out);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("V4.1注意力启动失败: ") + cudaGetErrorString(err));
    }
}

}  // namespace dsv41
