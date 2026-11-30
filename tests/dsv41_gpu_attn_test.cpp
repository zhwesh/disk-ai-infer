/**
 * V4.1注意力CPU/GPU基准。
 */
#include "models/deepseek v4.1 flash/attn.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;

static void cpu_attention(const std::vector<float>& q, const std::vector<float>& keys,
                          int nRaw, const std::vector<float>& comp, int nComp,
                          const std::vector<float>& sinks, int heads, int headDim,
                          std::vector<float>& out) {
    const int n = nRaw + nComp;
    const double scale = 1.0 / std::sqrt(static_cast<double>(headDim));
    out.assign(static_cast<size_t>(heads) * headDim, 0.0f);
    for (int h = 0; h < heads; ++h) {
        std::vector<double> score(n);
        double m = sinks[h];
        for (int t = 0; t < nRaw; ++t) {
            double dot = 0.0;
            for (int d = 0; d < headDim; ++d) {
                dot += q[static_cast<size_t>(h) * headDim + d] *
                    keys[static_cast<size_t>(t) * headDim + d];
            }
            score[t] = dot * scale;
            m = std::max(m, score[t]);
        }
        for (int t = 0; t < nComp; ++t) {
            double dot = 0.0;
            for (int d = 0; d < headDim; ++d) {
                dot += q[static_cast<size_t>(h) * headDim + d] *
                    comp[static_cast<size_t>(t) * headDim + d];
            }
            score[nRaw + t] = dot * scale;
            m = std::max(m, score[nRaw + t]);
        }
        double den = std::exp(static_cast<double>(sinks[h]) - m);
        for (int t = 0; t < n; ++t) {
            score[t] = std::exp(score[t] - m);
            den += score[t];
        }
        for (int d = 0; d < headDim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < nRaw; ++t) {
                acc += score[t] * keys[static_cast<size_t>(t) * headDim + d];
            }
            for (int t = 0; t < nComp; ++t) {
                acc += score[nRaw + t] * comp[static_cast<size_t>(t) * headDim + d];
            }
            out[static_cast<size_t>(h) * headDim + d] = static_cast<float>(acc / den);
        }
    }
}

int main() {
    const int heads = 64;
    const int headDim = 512;
    const int nRaw = 128;
    const int nComp = 16;
    std::vector<float> q(static_cast<size_t>(heads) * headDim);
    std::vector<float> keys(static_cast<size_t>(nRaw) * headDim);
    std::vector<float> comp(static_cast<size_t>(nComp) * headDim);
    std::vector<float> sinks(heads);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.0007 * i) * 0.1f;
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = std::cos(0.0011 * i) * 0.1f;
    for (size_t i = 0; i < comp.size(); ++i) comp[i] = std::sin(0.0013 * i) * 0.1f;
    for (int i = 0; i < heads; ++i) sinks[i] = 0.1f * std::sin(0.01f * i);
    std::vector<float> cpu;
    std::vector<float> gpu;
    cpu_attention(q, keys, nRaw, comp, nComp, sinks, heads, headDim, cpu);

    float* dq = nullptr;
    float* dk = nullptr;
    float* dc = nullptr;
    float* ds = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dq, q.size() * sizeof(float));
    cudaMalloc(&dk, keys.size() * sizeof(float));
    cudaMalloc(&dc, comp.size() * sizeof(float));
    cudaMalloc(&ds, sinks.size() * sizeof(float));
    cudaMalloc(&dy, cpu.size() * sizeof(float));
    cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, keys.data(), keys.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dc, comp.data(), comp.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, sinks.data(), sinks.size() * sizeof(float), cudaMemcpyHostToDevice);
    dsv41::attention_launch(dq, dk, nRaw, dc, nComp, ds, heads, headDim, dy, nullptr);
    cudaDeviceSynchronize();
    gpu.resize(cpu.size());
    cudaMemcpy(gpu.data(), dy, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double maxDiff = 0.0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(cpu[i] - gpu[i])));
    }
    auto t0 = Clock::now();
    for (int i = 0; i < 5; ++i) {
        cpu_attention(q, keys, nRaw, comp, nComp, sinks, heads, headDim, cpu);
    }
    auto t1 = Clock::now();
    for (int i = 0; i < 5; ++i) {
        cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dk, keys.data(), keys.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dc, comp.data(), comp.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, sinks.data(), sinks.size() * sizeof(float), cudaMemcpyHostToDevice);
        dsv41::attention_launch(dq, dk, nRaw, dc, nComp, ds, heads, headDim, dy, nullptr);
        cudaMemcpy(gpu.data(), dy, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
    }
    auto t2 = Clock::now();
    std::printf("heads=%d head_dim=%d raw=%d comp=%d max_diff=%.9g\n",
                heads, headDim, nRaw, nComp, maxDiff);
    std::printf("cpu_ms=%.3f gpu_ms=%.3f\n",
                1000.0 * std::chrono::duration<double>(t1 - t0).count() / 5,
                1000.0 * std::chrono::duration<double>(t2 - t1).count() / 5);
    cudaFree(dq); cudaFree(dk); cudaFree(dc); cudaFree(ds); cudaFree(dy);
    return 0;
}
