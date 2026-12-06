/**
 * V4.1模型实现。
 */
#include "models/deepseek v4.1 flash/model.h"

#include "models/deepseek v4.1 flash/engram.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace dsv41 {
namespace {

GpuTensorCache* gEngramCache = nullptr;   // Engram投影缓存

/**
 * 通过Engram缓存计算投影。
 * @param model 主模型
 * @param name 张量名
 * @param x 输入
 * @param y 输出
 * @returns 是否成功
 */
bool engramGpuLinear(const gguf::Model& model, const std::string& name,
                     const std::vector<float>& x, std::vector<float>& y) {
    return gEngramCache != nullptr && gpu_linear(*gEngramCache, model, name, x, y);
}

/**
 * 读取环境变量容量，单位MB。
 * @param name 变量名
 * @param fallback 默认值
 * @returns 容量字节数
 */
size_t cacheBytes(const char* name, size_t fallbackMb) {
    size_t mb = fallbackMb;
    if (const char* value = std::getenv(name)) {
        mb = static_cast<size_t>(std::atoi(value));
    }
    return mb * 1024ULL * 1024ULL;
}

}  // namespace

DeepSeek41Model::DeepSeek41Model(const infer::ModelOptions& options)
    {
    model_.add_shards(options.firstShard);
    if (model_.files.empty()) {
        throw std::runtime_error("未加载任何GGUF分片");
    }
    const size_t hostMb = cacheBytes("DSV41_HOST_MB", 10240) / (1024ULL * 1024ULL);
    model_.enable_host_attn_cache(hostMb * 1024ULL * 1024ULL);
    if (!options.engramShard.empty() && options.engramShard != "-") {
        engram_.open(options.engramShard);
        engramPtr_ = &engram_;
    }
    config_ = load_config(*model_.files[0]);
    if (!tokenizer_.load(*model_.files[0])) {
        throw std::runtime_error("tokenizer加载失败");
    }
    adapter_ = std::make_unique<TokenizerAdapter>(
        tokenizer_,
        static_cast<int>(model_.files[0]->get_uint("tokenizer.ggml.bos_token_id", 0)),
        static_cast<int>(model_.files[0]->get_uint("tokenizer.ggml.eos_token_id", 1)));
    std::string error;
    if (!template_.validate(*adapter_, error)) {
        throw std::runtime_error(error);
    }
    setupCaches();
    state_.layers.resize(static_cast<size_t>(config_.nLayer));
}

DeepSeek41Model::~DeepSeek41Model() {
    set_expert_cache(nullptr);
    set_tensor_cache(nullptr);
    set_attention_tensor_cache(nullptr);
    set_output_tensor_cache(nullptr);
    set_engram_gpu_linear(nullptr);
    gEngramCache = nullptr;
}

void DeepSeek41Model::setupCaches() {
    if (std::getenv("DSV41_CPU") != nullptr) {
        return;
    }
    expertCache_ = std::make_unique<GpuExpertCache>(cacheBytes("DSV41_GPU_MB", 4200));
    set_expert_cache(expertCache_.get());
    tensorCache_ = std::make_unique<GpuTensorCache>(cacheBytes("DSV41_TENSOR_MB", 1500));
    set_tensor_cache(tensorCache_.get());
    const size_t attnMb = cacheBytes("DSV41_ATTN_MB", 4800) / (1024ULL * 1024ULL);
    if (attnMb > 0) {
        attnCache_ = std::make_unique<GpuTensorCache>(attnMb * 1024ULL * 1024ULL);
        set_attention_tensor_cache(attnCache_.get());
    }
    const size_t outputMb = cacheBytes("DSV41_OUTPUT_MB", 620) / (1024ULL * 1024ULL);
    if (outputMb > 0) {
        outputCache_ = std::make_unique<GpuTensorCache>(outputMb * 1024ULL * 1024ULL);
        set_output_tensor_cache(outputCache_.get());
    }
    const size_t engramMb = cacheBytes("DSV41_ENGRAM_MB", 256) / (1024ULL * 1024ULL);
    if (engramMb > 0) {
        engramCache_ = std::make_unique<GpuTensorCache>(engramMb * 1024ULL * 1024ULL);
        gEngramCache = engramCache_.get();
        set_engram_gpu_linear(engramGpuLinear);
    }
}

bool DeepSeek41Model::forward(int token, int pos, std::vector<float>& logits) {
    if (!forward_step(model_, engramPtr_, config_, token, history_, config_.nLayer, pos,
                      state_, logits)) {
        return false;
    }
    history_.push_back(token);
    return true;
}

void DeepSeek41Model::reset() {
    state_ = ForwardState();
    state_.layers.resize(static_cast<size_t>(config_.nLayer));
    history_.clear();
}

infer::CacheCounters DeepSeek41Model::cacheCounters() const {
    infer::CacheCounters counters;
    if (expertCache_) {
        counters.expertHits = expertCache_->hits();
        counters.expertMisses = expertCache_->misses();
        counters.hits += counters.expertHits;
        counters.misses += counters.expertMisses;
    }
    const GpuTensorCache* caches[] = {tensorCache_.get(), attnCache_.get(),
                                      outputCache_.get(), engramCache_.get()};
    for (const GpuTensorCache* cache : caches) {
        if (cache != nullptr) {
            counters.hits += cache->hits();
            counters.misses += cache->misses();
        }
    }
    return counters;
}

int DeepSeek41Model::fallbackCount() const {
    return gpu_expert_fallbacks();
}

std::string DeepSeek41Model::cacheReport() const {
    std::string out;
    char line[256];
    if (expertCache_) {
        std::snprintf(line, sizeof(line),
                      "gpu expert cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f "
                      "disk_mb=%.1f h2d_mb=%.1f\n",
                      expertCache_->hits(), expertCache_->misses(),
                      expertCache_->evictions(),
                      expertCache_->used_bytes() / (1024.0 * 1024.0),
                      expertCache_->disk_bytes() / (1024.0 * 1024.0),
                      expertCache_->h2d_bytes() / (1024.0 * 1024.0));
        out += line;
        std::snprintf(line, sizeof(line),
                      "gpu expert time: read=%.3f h2d=%.3f compute=%.3f\n",
                      expertCache_->read_seconds(), expertCache_->h2d_seconds(),
                      expertCache_->compute_seconds());
        out += line;
    }
    struct NamedCache {
        const char* label;
        const GpuTensorCache* cache;
    };
    const NamedCache named[] = {{"tensor", tensorCache_.get()},
                                {"attn", attnCache_.get()},
                                {"output", outputCache_.get()},
                                {"engram", engramCache_.get()}};
    for (const NamedCache& item : named) {
        if (item.cache == nullptr) {
            continue;
        }
        std::snprintf(line, sizeof(line),
                      "gpu %s cache: hits=%zu misses=%zu evictions=%zu used_mb=%.1f "
                      "disk_mb=%.1f h2d_mb=%.1f\n",
                      item.label, item.cache->hits(), item.cache->misses(),
                      item.cache->evictions(),
                      item.cache->used_bytes() / (1024.0 * 1024.0),
                      item.cache->disk_bytes() / (1024.0 * 1024.0),
                      item.cache->h2d_bytes() / (1024.0 * 1024.0));
        out += line;
    }
    size_t hits = 0;
    size_t misses = 0;
    size_t bytes = 0;
    model_.host_cache_stats(hits, misses, bytes);
    size_t attnBytes = 0;
    size_t shexpBytes = 0;
    size_t outputBytes = 0;
    model_.host_cache_breakdown(attnBytes, shexpBytes, outputBytes);
    std::snprintf(line, sizeof(line),
                  "host-cache hits=%zu misses=%zu bytes=%.1fMB attn=%.1fMB shexp=%.1fMB "
                  "out=%.1fMB\n",
                  hits, misses, static_cast<double>(bytes) / (1024.0 * 1024.0),
                  static_cast<double>(attnBytes) / (1024.0 * 1024.0),
                  static_cast<double>(shexpBytes) / (1024.0 * 1024.0),
                  static_cast<double>(outputBytes) / (1024.0 * 1024.0));
    out += line;
    return out;
}

namespace {

/**
 * 创建V4.1模型。
 * @param options 加载选项
 * @returns 模型实例
 */
std::unique_ptr<infer::IModel> createDeepSeek41(const infer::ModelOptions& options) {
    return std::make_unique<DeepSeek41Model>(options);
}

/**
 * 注册V4.1架构。
 */
struct DeepSeek41Registration {
    DeepSeek41Registration() {
        infer::ModelRegistry::registerArch("deepseek41", createDeepSeek41);
    }
};

DeepSeek41Registration gRegistration;   // 静态注册

}  // namespace

}  // namespace dsv41
