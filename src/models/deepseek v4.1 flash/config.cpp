/**
 * DeepSeek-V4.1-Flash-1017配置读取。
 */
#include "models/deepseek v4.1 flash/config.h"

#include <algorithm>
#include <cstdlib>

#include <iostream>
#include <stdexcept>

namespace dsv41 {
namespace {

/**
 * 读取必需的无符号整数。
 */
uint64_t require_uint(const gguf::File& file, const char* key) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) {
        throw std::runtime_error(std::string("缺少GGUF键: ") + key);
    }
    return file.get_uint(key);
}

/**
 * 读取必需的浮点数。
 */
float require_float(const gguf::File& file, const char* key) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) {
        throw std::runtime_error(std::string("缺少GGUF键: ") + key);
    }
    return file.get_float(key);
}

/**
 * 读取必需的整数数组。
 */
std::vector<int64_t> get_ints_any(const gguf::File& file, std::initializer_list<const char*> keys) {
    for (const char* key : keys) {
        if (file.metadata.count(key)) {
            return file.get_ints(key);
        }
    }
    return {};
}

uint64_t get_uint_any(const gguf::File& file, std::initializer_list<const char*> keys,
                      uint64_t fallback = 0) {
    for (const char* key : keys) {
        if (file.metadata.count(key)) {
            return file.get_uint(key);
        }
    }
    return fallback;
}

std::vector<int> require_ints(const gguf::File& file, const char* key) {
    const auto values = file.get_ints(key);
    if (values.empty()) {
        throw std::runtime_error(std::string("缺少或为空的GGUF数组: ") + key);
    }
    std::vector<int> result;
    result.reserve(values.size());
    for (int64_t value : values) {
        result.push_back(static_cast<int>(value));
    }
    return result;
}

}  // namespace

Config load_config(const gguf::File& file) {
    Config config;
    config.nLayer = static_cast<int>(require_uint(file, "deepseek41.block_count"));
    config.nEmbd = static_cast<int>(require_uint(file, "deepseek41.embedding_length"));
    config.nHead = static_cast<int>(require_uint(file, "deepseek41.attention.head_count"));
    config.nHeadKv = static_cast<int>(require_uint(file, "deepseek41.attention.head_count_kv"));
    config.headDim = static_cast<int>(require_uint(file, "deepseek41.attention.key_length"));
    config.qLora = static_cast<int>(require_uint(file, "deepseek41.attention.q_lora_rank"));
    config.oLora = static_cast<int>(require_uint(file, "deepseek41.attention.output_lora_rank"));
    config.oGroups = static_cast<int>(require_uint(file, "deepseek41.attention.output_group_count"));
    config.hcMult = static_cast<int>(require_uint(file, "deepseek41.hyper_connection.count"));
    config.hcDim = config.hcMult * config.nEmbd;
    config.hcMixDim = (2 + config.hcMult) * config.hcMult;
    config.sinkhornIter = static_cast<int>(require_uint(file, "deepseek41.hyper_connection.sinkhorn_iterations"));
    config.hcEps = require_float(file, "deepseek41.hyper_connection.epsilon");
    config.nExpert = static_cast<int>(require_uint(file, "deepseek41.expert_count"));
    config.nExpertUsed = static_cast<int>(require_uint(file, "deepseek41.expert_used_count"));
    config.nExpertShared = static_cast<int>(require_uint(file, "deepseek41.expert_shared_count"));
    config.nFfExp = static_cast<int>(require_uint(file, "deepseek41.expert_feed_forward_length"));
    config.idxHead = static_cast<int>(require_uint(file, "deepseek41.attention.indexer.head_count"));
    config.idxDim = static_cast<int>(require_uint(file, "deepseek41.attention.indexer.key_length"));
    config.idxTopK = static_cast<int>(require_uint(file, "deepseek41.attention.indexer.top_k"));
    config.slidingWindow = static_cast<int>(require_uint(file, "deepseek41.attention.sliding_window"));
    config.rmsEps = require_float(file, "deepseek41.attention.layer_norm_rms_epsilon");
    config.ropeDim = static_cast<int>(require_uint(file, "deepseek41.rope.dimension_count"));
    config.ropeBase = require_float(file, "deepseek41.rope.freq_base");
    config.compressRopeBase = require_float(file, "deepseek41.attention.compress_rope_freq_base");
    config.ropeType = file.get_string("deepseek41.rope.scaling.type");
    config.yarnFactor = require_float(file, "deepseek41.rope.scaling.factor");
    config.yarnOrigCtx = static_cast<int>(require_uint(file, "deepseek41.rope.scaling.original_context_length"));
    config.yarnBetaFast = file.get_float("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    config.yarnBetaSlow = file.get_float("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);

    config.candidateSource = static_cast<int>(get_uint_any(file, {
        "deepseek41.attention.indexer.candidate_source_layer",
        "deepseek41.attention.candidate_source_layer_id"}));
    config.candidateTopKBlocks = static_cast<int>(get_uint_any(file, {
        "deepseek41.attention.indexer.candidate_top_k_blocks",
        "deepseek41.attention.candidate_topk_blocks"}));
    if (const char* topkEnv = std::getenv("DSV41_IDX_TOPK")) {
        int value = std::atoi(topkEnv);
        if (value > 0) config.idxTopK = value;
    }
    if (const char* blocksEnv = std::getenv("DSV41_CAND_BLOCKS")) {
        int value = std::atoi(blocksEnv);
        if (value > 0) config.candidateTopKBlocks = value;
    }
    config.candidateBlockSize = static_cast<int>(get_uint_any(file, {
        "deepseek41.attention.indexer.candidate_block_size",
        "deepseek41.attention.candidate_block_size"}));
    config.expertScale = require_float(file, "deepseek41.expert_weights_scale");
    config.expertNorm = file.get_bool("deepseek41.expert_weights_norm");
    config.expertGating = static_cast<int>(require_uint(file, "deepseek41.expert_gating_func"));
    config.expertScoring = file.get_string("deepseek41.expert_scoring_func");
    if (config.expertScoring.empty()) {
        config.expertScoring = "sqrtsoftplus";
    }
    config.compressRatios = require_ints(file, "deepseek41.attention.compress_ratios");
    config.kvSource = require_ints(file, "deepseek41.attention.kv_source_layers");
    config.indexSource = require_ints(file, "deepseek41.attention.indexer.source_layers");
    config.engramLayers = require_ints(file, "deepseek41.ple.layers");
    config.engramHeads = static_cast<int>(require_uint(file, "deepseek41.ple.heads_per_ngram"));
    config.engramNgram = static_cast<int>(require_uint(file, "deepseek41.ple.ngram_size"));
    config.engramDim = static_cast<int>(require_uint(file, "deepseek41.embedding_length_per_layer_input"));
    config.engramPad = static_cast<int>(require_uint(file, "deepseek41.engram.pad_token_id"));
    const auto tokenMap = file.get_ints("deepseek41.engram.token_map");
    config.engramTokenMap.assign(tokenMap.begin(), tokenMap.end());
    config.engramPrimes = get_ints_any(file, {"deepseek41.ple.head_vocab_sizes"});
    config.engramOffsets = get_ints_any(file, {"deepseek41.ple.head_offsets"});
    config.engramMultipliers = get_ints_any(file, {"deepseek41.ple.layer_multipliers"});
    const int nCols = (config.engramNgram - 1) * config.engramHeads;
    if (static_cast<int>(config.engramPrimes.size()) == nCols * static_cast<int>(config.engramLayers.size()) &&
        static_cast<int>(config.engramOffsets.size()) == static_cast<int>(config.engramPrimes.size())) {
        config.engramRows.clear();
        for (size_t e = 0; e < config.engramLayers.size(); ++e) {
            int64_t rows = 0;
            for (int c = 0; c < nCols; ++c) {
                rows += config.engramPrimes[e * nCols + c];
            }
            config.engramRows.push_back(rows);
        }
    }
    config.swigluExp = file.get_floats("deepseek41.swiglu_clamp_exp");
    config.swigluShexp = file.get_floats("deepseek41.swiglu_clamp_shexp");

    if (config.nLayer != 40 || config.nEmbd != 5120 || config.nHead != 64 ||
        config.nHeadKv != 1 || config.headDim != 512 || config.qLora != 1280 ||
        config.oLora != 1024 || config.oGroups != 8 || config.hcMult != 4 ||
        config.nExpert != 384 || config.nExpertUsed != 6 || config.nFfExp != 2304) {
        throw std::runtime_error("V4.1配置维度与实现不一致");
    }
    if (static_cast<int>(config.compressRatios.size()) < config.nLayer) {
        throw std::runtime_error("V4.1压缩比数量少于层数");
    }
    config.compressRatios.resize(config.nLayer);
    config.kvSourceLayer.assign(config.nLayer, -1);
    config.topkSourceLayer.assign(config.nLayer, -1);
    int lastKv = -1;
    int lastIdx = -1;
    for (int il = 0; il < config.nLayer; ++il) {
        if (std::find(config.kvSource.begin(), config.kvSource.end(), il) != config.kvSource.end()) {
            lastKv = il;
        }
        if (std::find(config.indexSource.begin(), config.indexSource.end(), il) != config.indexSource.end()) {
            lastIdx = il;
        }
        if (config.compressRatios[il] == 0) {
            continue;
        }
        if (lastKv < 0 || lastIdx < 0) {
            throw std::runtime_error("V4.1压缩层缺少源层");
        }
        config.kvSourceLayer[il] = lastKv;
        config.topkSourceLayer[il] = lastIdx;
    }
    if (config.engramRows.size() != config.engramLayers.size()) {
        throw std::runtime_error("V4.1 Engram层数与行数不一致");
    }
    return config;
}

void print_config(const Config& config) {
    std::cout << "layers=" << config.nLayer << " hidden=" << config.nEmbd
              << " heads=" << config.nHead << " kv_heads=" << config.nHeadKv
              << " head_dim=" << config.headDim << "\n";
    std::cout << "q_lora=" << config.qLora << " o_lora=" << config.oLora
              << " o_groups=" << config.oGroups << " q_dim=" << config.qDim()
              << " o_in=" << config.oIn() << "\n";
    std::cout << "hc_mult=" << config.hcMult << " hc_dim=" << config.hcDim
              << " hc_mix_dim=" << config.hcMixDim << " sinkhorn=" << config.sinkhornIter
              << " hc_eps=" << config.hcEps << "\n";
    std::cout << "experts=" << config.nExpert << " used=" << config.nExpertUsed
              << " shared=" << config.nExpertShared << " ff_exp=" << config.nFfExp
              << " scale=" << config.expertScale << " norm=" << config.expertNorm
              << " gating=" << config.expertGating << " scoring=" << config.expertScoring << "\n";
    std::cout << "indexer heads=" << config.idxHead << " dim=" << config.idxDim
              << " top_k=" << config.idxTopK << " sliding=" << config.slidingWindow
              << " rms_eps=" << config.rmsEps << "\n";
    std::cout << "rope dim=" << config.ropeDim << " base=" << config.ropeBase
              << " compress_base=" << config.compressRopeBase << " type=" << config.ropeType
              << " yarn=" << config.yarnFactor << " orig_ctx=" << config.yarnOrigCtx
              << " beta_fast=" << config.yarnBetaFast << " beta_slow=" << config.yarnBetaSlow << "\n";
    std::cout << "engram heads=" << config.engramHeads << " dim=" << config.engramDim
              << " ngram=" << config.engramNgram << " pad=" << config.engramPad
              << " layers=";
    for (size_t i = 0; i < config.engramLayers.size(); ++i) {
        std::cout << (i ? "," : "") << config.engramLayers[i];
    }
    std::cout << " rows=";
    for (size_t i = 0; i < config.engramRows.size(); ++i) {
        std::cout << (i ? "," : "") << config.engramRows[i];
    }
    std::cout << "\n";
    std::cout << "kv_source=";
    for (size_t i = 0; i < config.kvSource.size(); ++i) {
        std::cout << (i ? "," : "") << config.kvSource[i];
    }
    std::cout << " index_source=";
    for (size_t i = 0; i < config.indexSource.size(); ++i) {
        std::cout << (i ? "," : "") << config.indexSource[i];
    }
    std::cout << "\n";
    std::cout << "candidate source=" << config.candidateSource
              << " topk_blocks=" << config.candidateTopKBlocks
              << " block=" << config.candidateBlockSize << "\n";
    std::cout << "compress_ratios=";
    for (size_t i = 0; i < config.compressRatios.size(); ++i) {
        std::cout << (i ? "," : "") << config.compressRatios[i];
    }
    std::cout << "\n";
}

}  // namespace dsv41
