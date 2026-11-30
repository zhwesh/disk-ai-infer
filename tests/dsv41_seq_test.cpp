#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/layer.h"
#include "models/deepseek v4.1 flash/gpu.h"
#include "models/deepseek v4.1 flash/engram.h"
#include "core/gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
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
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <first-shard> [engram]\n", argv[0]);
        return 1;
    }
    gguf::Model model;
    model.add_shards(argv[1]);
    gguf::File meta;
    meta.open(argv[1]);
    const dsv41::Config config = dsv41::load_config(meta);
    std::unique_ptr<dsv41::GpuExpertCache> gpuCache;
    std::unique_ptr<dsv41::GpuTensorCache> tensorCache;
    std::unique_ptr<dsv41::GpuTensorCache> attnCache;
    std::unique_ptr<dsv41::GpuTensorCache> outputCache;
    std::unique_ptr<dsv41::GpuTensorCache> engramCache;
    const bool useGpu = std::getenv("DSV41_CPU") == nullptr;
    if (useGpu && std::getenv("DSV41_NO_EXPERT") == nullptr) {
        gpuCache = std::make_unique<dsv41::GpuExpertCache>(5120ULL * 1024ULL * 1024ULL);
        dsv41::set_expert_cache(gpuCache.get());
    }
    if (useGpu && std::getenv("DSV41_NO_TENSOR") == nullptr) {
        tensorCache = std::make_unique<dsv41::GpuTensorCache>(1024ULL * 1024ULL * 1024ULL);
        dsv41::set_tensor_cache(tensorCache.get());
    }
    if (useGpu && std::getenv("DSV41_NO_ATTN") == nullptr) {
        attnCache = std::make_unique<dsv41::GpuTensorCache>(3584ULL * 1024ULL * 1024ULL);
        dsv41::set_attention_tensor_cache(attnCache.get());
    }
    if (useGpu && std::getenv("DSV41_NO_OUTPUT") == nullptr) {
        outputCache = std::make_unique<dsv41::GpuTensorCache>(512ULL * 1024ULL * 1024ULL);
        dsv41::set_output_tensor_cache(outputCache.get());
    }
    if (useGpu && std::getenv("DSV41_NO_ENGRAM") == nullptr) {
        engramCache = std::make_unique<dsv41::GpuTensorCache>(256ULL * 1024ULL * 1024ULL);
        gEngramCache = engramCache.get();
        dsv41::set_engram_gpu_linear(engramGpuLinear);
    }
    gguf::File engram;
    const bool withEngram = argc > 2 && std::string(argv[2]) != "-";
    if (withEngram) {
        engram.open(argv[2]);
    }
    const int layers = argc > 3 ? std::atoi(argv[3]) : 40;
    dsv41::ForwardState state;
    std::vector<int> history;
    std::vector<int> tokens = {13, 438, 446, 271};
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::vector<float> logits;
        if (!dsv41::forward_step(model, withEngram ? &engram : nullptr, config,
                                 tokens[i], history, layers, static_cast<int>(i),
                                 state, logits)) {
            std::fprintf(stderr, "forward_step failed at %zu\n", i);
            return 1;
        }
        int best = 0;
        for (size_t j = 1; j < logits.size(); ++j) {
            if (logits[j] > logits[best]) best = static_cast<int>(j);
        }
        std::printf("pos=%zu token=%d argmax=%d logit=%.6f\n", i, tokens[i],
                    best, logits[best]);
        history.push_back(tokens[i]);
    }
    dsv41::set_expert_cache(nullptr);
    dsv41::set_tensor_cache(nullptr);
    dsv41::set_attention_tensor_cache(nullptr);
    dsv41::set_output_tensor_cache(nullptr);
    dsv41::set_engram_gpu_linear(nullptr);
    gEngramCache = nullptr;
    return 0;
}
