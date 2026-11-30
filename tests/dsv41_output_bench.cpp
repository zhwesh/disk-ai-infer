/**
 * 输出层 CPU/GPU 投影基准。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/gpu.h"
#include "models/deepseek v4.1 flash/linear.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "用法: %s <first-shard> [cacheMB] [reps]\n", argv[0]);
        return 2;
    }
    const size_t cacheMb = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1024;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
    gguf::Model model;
    model.add_shards(argv[1]);
    std::vector<float> x(5120);
    for (int i = 0; i < 5120; ++i) {
        x[static_cast<size_t>(i)] = std::sin(0.001 * i) * 0.02f;
    }
    std::vector<float> cpu;
    std::vector<float> gpu;
    if (!dsv41::linear(model, "output.weight", x, cpu)) {
        std::fprintf(stderr, "CPU linear failed\n");
        return 1;
    }
    dsv41::GpuTensorCache cache(cacheMb * 1024ULL * 1024ULL);
    if (!dsv41::gpu_linear(cache, model, "output.weight", x, gpu)) {
        std::fprintf(stderr, "GPU linear failed\n");
        return 1;
    }
    double maxDiff = 0.0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(cpu[i] - gpu[i])));
    }
    auto warm = Clock::now();
    std::vector<float> tmp;
    dsv41::linear(model, "output.weight", x, tmp);
    dsv41::gpu_linear(cache, model, "output.weight", x, tmp);
    std::printf("warmup %.3fs\n", seconds(warm, Clock::now()));
    auto t0 = Clock::now();
    for (int i = 0; i < reps; ++i) {
        dsv41::linear(model, "output.weight", x, tmp);
    }
    auto t1 = Clock::now();
    for (int i = 0; i < reps; ++i) {
        dsv41::gpu_linear(cache, model, "output.weight", x, tmp);
    }
    auto t2 = Clock::now();
    const double cpuMs = 1000.0 * seconds(t0, t1) / reps;
    const double gpuMs = 1000.0 * seconds(t1, t2) / reps;
    std::printf("output rows=%zu cols=5120 cache=%zuMB reps=%d\n", cpu.size(), cacheMb, reps);
    std::printf("cpu_ms=%.3f gpu_ms=%.3f max_diff=%.9g\n", cpuMs, gpuMs, maxDiff);
    std::printf("gpu hits=%llu misses=%llu evictions=%llu used=%zu\n",
                static_cast<unsigned long long>(cache.hits()),
                static_cast<unsigned long long>(cache.misses()),
                static_cast<unsigned long long>(cache.evictions()), cache.used_bytes());
    return 0;
}
