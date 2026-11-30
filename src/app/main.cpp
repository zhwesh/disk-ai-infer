#include "models/deepseek41/config.h"
#include "models/deepseek41/layer.h"
#include "models/deepseek41/gpu.h"
#include "models/deepseek41/engram.h"
#include "core/gguf.h"
#include "models/deepseek41/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

dsv41::GpuTensorCache* gEngramCache = nullptr;

bool engramGpuLinear(const gguf::Model& model, const std::string& name,
                     const std::vector<float>& x, std::vector<float>& y) {
    return gEngramCache != nullptr && dsv41::gpu_linear(*gEngramCache, model, name, x, y);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <first-shard> <engram|-> [tokens] [prompt]\n", argv[0]);
        return 1;
    }
    gguf::Model model;
    model.add_shards(argv[1]);
    {
        size_t hostMb = 10240;
        if (const char* env = std::getenv("DSV41_HOST_MB")) {
            hostMb = static_cast<size_t>(std::strtoull(env, nullptr, 10));
        }
        model.enable_host_attn_cache(hostMb * 1024ull * 1024ull);
    }
    gguf::File engram;
    gguf::File* engramPtr = nullptr;
    if (std::string(argv[2]) != "-") {
        engram.open(argv[2]);
        engramPtr = &engram;
    }
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    std::unique_ptr<dsv41::GpuExpertCache> gpuCache;
    std::unique_ptr<dsv41::GpuTensorCache> tensorCache;
    std::unique_ptr<dsv41::GpuTensorCache> attnCache;
    std::unique_ptr<dsv41::GpuTensorCache> outputCache;
    std::unique_ptr<dsv41::GpuTensorCache> engramCache;
    if (std::getenv("DSV41_CPU") == nullptr) {
        size_t mb = 4736;
        if (const char* value = std::getenv("DSV41_GPU_MB")) {
            mb = static_cast<size_t>(std::atoi(value));
        }
        gpuCache = std::make_unique<dsv41::GpuExpertCache>(mb * 1024ULL * 1024ULL);
        dsv41::set_expert_cache(gpuCache.get());
        size_t tensorMb = 1728;
        if (const char* value = std::getenv("DSV41_TENSOR_MB")) {
            tensorMb = static_cast<size_t>(std::atoi(value));
        }
        tensorCache = std::make_unique<dsv41::GpuTensorCache>(tensorMb * 1024ULL * 1024ULL);
        dsv41::set_tensor_cache(tensorCache.get());
        size_t attnMb = 4224;
        if (const char* value = std::getenv("DSV41_ATTN_MB")) {
            attnMb = static_cast<size_t>(std::atoi(value));
        }
        if (attnMb > 0) {
            attnCache = std::make_unique<dsv41::GpuTensorCache>(attnMb * 1024ULL * 1024ULL);
            dsv41::set_attention_tensor_cache(attnCache.get());
        }
        size_t outputMb = 640;
        if (const char* value = std::getenv("DSV41_OUTPUT_MB")) {
            outputMb = static_cast<size_t>(std::atoi(value));
        }
        if (outputMb > 0) {
            outputCache = std::make_unique<dsv41::GpuTensorCache>(outputMb * 1024ULL * 1024ULL);
            dsv41::set_output_tensor_cache(outputCache.get());
        }
        size_t engramMb = 256;
        if (const char* value = std::getenv("DSV41_ENGRAM_MB")) {
            engramMb = static_cast<size_t>(std::atoi(value));
        }
        if (engramMb > 0) {
            engramCache = std::make_unique<dsv41::GpuTensorCache>(engramMb * 1024ULL * 1024ULL);
            gEngramCache = engramCache.get();
            dsv41::set_engram_gpu_linear(engramGpuLinear);
        }
    }
    const int count = argc > 3 ? std::atoi(argv[3]) : 4;
    const bool ignoreEos = std::getenv("DSV41_IGNORE_EOS") != nullptr;
    std::vector<int> prompt{13};
    dsv41::Tokenizer tokenizer;
    if (argc > 4) {
        if (!tokenizer.load(*model.files[0])) {
            std::fprintf(stderr, "tokenizer load failed\n");
            return 1;
        }
        prompt = tokenizer.encode(argv[4]);
        prompt.insert(prompt.begin(), 0);   // V4.1文本提示以BOS起始
        if (prompt.empty()) {
            std::fprintf(stderr, "empty prompt\n");
            return 1;
        }
    }
    dsv41::ForwardState state;
    std::vector<int> history;
    int pos = 0;
    int next = 0;
    float nextLogit = 0.0f;
    gguf::reset_io_stats();
    const auto start = std::chrono::steady_clock::now();
    for (int token : prompt) {
        std::vector<float> logits;
        if (!dsv41::forward_step(model, engramPtr, config, token, history, 40, pos, state, logits)) {
            std::fprintf(stderr, "forward failed at pos=%d\n", pos);
            return 1;
        }
        next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        nextLogit = logits[static_cast<size_t>(next)];
        history.push_back(token);
        ++pos;
    }
    std::vector<int> output;
    for (int i = 0; i < count; ++i) {
        if (next == 1 && !ignoreEos) {
            break;
        }
        output.push_back(next);
        std::printf("pos=%d token=%d logit=%.6f\n", pos, next,
                    nextLogit);
        if (i + 1 < count) {
            std::vector<float> logits;
            if (!dsv41::forward_step(model, engramPtr, config, next, history, 40, pos, state, logits)) {
                std::fprintf(stderr, "forward failed at pos=%d\n", pos);
                return 1;
            }
            next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            nextLogit = logits[static_cast<size_t>(next)];
            history.push_back(output.back());
            ++pos;
        }
    }
    std::printf("gpu expert fallbacks=%d\n", dsv41::gpu_expert_fallbacks());
    if (gpuCache) {
        dsv41::set_expert_cache(nullptr);
        dsv41::set_tensor_cache(nullptr);
        dsv41::set_attention_tensor_cache(nullptr);
        dsv41::set_output_tensor_cache(nullptr);
        dsv41::set_engram_gpu_linear(nullptr);
        gEngramCache = nullptr;
        std::printf("gpu expert cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f disk_mb=%.1f h2d_mb=%.1f\n",
                    gpuCache->hits(), gpuCache->misses(), gpuCache->evictions(),
                    gpuCache->used_bytes() / (1024.0 * 1024.0),
                    gpuCache->disk_bytes() / (1024.0 * 1024.0),
                    gpuCache->h2d_bytes() / (1024.0 * 1024.0));
        std::printf("gpu expert time: read=%.3f h2d=%.3f compute=%.3f\n",
                    gpuCache->read_seconds(), gpuCache->h2d_seconds(),
                    gpuCache->compute_seconds());
    }
    if (tensorCache) {
        std::printf("gpu tensor cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f disk_mb=%.1f h2d_mb=%.1f\n",
                    tensorCache->hits(), tensorCache->misses(), tensorCache->evictions(),
                    tensorCache->used_bytes() / (1024.0 * 1024.0),
                    tensorCache->disk_bytes() / (1024.0 * 1024.0),
                    tensorCache->h2d_bytes() / (1024.0 * 1024.0));
    }
    if (attnCache) {
        std::printf("gpu attn cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f disk_mb=%.1f h2d_mb=%.1f\n",
                    attnCache->hits(), attnCache->misses(), attnCache->evictions(),
                    attnCache->used_bytes() / (1024.0 * 1024.0),
                    attnCache->disk_bytes() / (1024.0 * 1024.0),
                    attnCache->h2d_bytes() / (1024.0 * 1024.0));
    }
    if (outputCache) {
        std::printf("gpu output cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f disk_mb=%.1f h2d_mb=%.1f\n",
                    outputCache->hits(), outputCache->misses(), outputCache->evictions(),
                    outputCache->used_bytes() / (1024.0 * 1024.0),
                    outputCache->disk_bytes() / (1024.0 * 1024.0),
                    outputCache->h2d_bytes() / (1024.0 * 1024.0));
    }
    if (engramCache) {
        std::printf("gpu engram cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f disk_mb=%.1f h2d_mb=%.1f\n",
                    engramCache->hits(), engramCache->misses(), engramCache->evictions(),
                    engramCache->used_bytes() / (1024.0 * 1024.0),
                    engramCache->disk_bytes() / (1024.0 * 1024.0),
                    engramCache->h2d_bytes() / (1024.0 * 1024.0));
    }
    if (argc > 4) {
        std::printf("prompt=%s\n", argv[4]);
        std::printf("output=%s\n", tokenizer.decode(output).c_str());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::printf("elapsed=%.3f s\n", elapsed.count());
    std::printf("io_seconds=%.3f io_read_mb=%.1f\n",
                gguf::read_seconds(), gguf::read_bytes() / (1024.0 * 1024.0));
    if (std::getenv("DSV41_IO_TOP") != nullptr) {
        size_t hits = 0, misses = 0, cbytes = 0;
        model.host_cache_stats(hits, misses, cbytes);
        size_t ca = 0, cs = 0, co = 0;
        model.host_cache_breakdown(ca, cs, co);
        std::fprintf(stderr, "host-cache hits=%zu misses=%zu bytes=%.1fMB attn=%.1fMB shexp=%.1fMB out=%.1fMB\n",
                     hits, misses, static_cast<double>(cbytes) / (1024.0 * 1024.0),
                     static_cast<double>(ca) / (1024.0 * 1024.0),
                     static_cast<double>(cs) / (1024.0 * 1024.0),
                     static_cast<double>(co) / (1024.0 * 1024.0));
        gguf::dump_read_stats(20);
    }
    return 0;
}
