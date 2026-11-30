/**
 * DeepSeek-V4.1-Flash-1017张量索引实现。
 */
#include "models/deepseek v4.1 flash/tensors.h"

#include <stdexcept>
#include <string>
#include <iostream>

namespace dsv41 {
namespace {

/**
 * 查找必需张量。
 */
const gguf::TensorInfo* require(const gguf::Model& model, const std::string& name) {
    const gguf::TensorInfo* tensor = model.find(name);
    if (!tensor) {
        throw std::runtime_error("缺少GGUF张量: " + name);
    }
    return tensor;
}

/**
 * 查找可选张量。
 */
const gguf::TensorInfo* optional(const gguf::Model& model, const std::string& name) {
    return model.find(name);
}

/**
 * 判断层号是否在数组内。
 */
bool has_layer(const std::vector<int>& layers, int layer) {
    for (int value : layers) {
        if (value == layer) {
            return true;
        }
    }
    return false;
}

}  // namespace

TensorMap load_tensors(const gguf::Model& model, const gguf::File* engram, const Config& config) {
    TensorMap tensors;
    tensors.tokenEmbd = require(model, "token_embd.weight");
    tensors.outputNorm = require(model, "output_norm.weight");
    tensors.output = require(model, "output.weight");
    tensors.engramTokenMap = model.find("engram_token_map.weight");
    tensors.engramPrimes = model.find("engram_primes.weight");
    tensors.engramOffsets = model.find("engram_offsets.weight");
    tensors.engramMultipliers = model.find("engram_multipliers.weight");
    if (engram) {
        tensors.engramTable = engram->find("per_layer_token_embd.weight");
        if (!tensors.engramTable) {
            throw std::runtime_error("缺少Engram张量: per_layer_token_embd.weight");
        }
    }

    tensors.layers.resize(config.nLayer);
    for (int layer = 0; layer < config.nLayer; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        LayerTensors& t = tensors.layers[layer];
        t.attnNorm = require(model, p + "attn_norm.weight");
        t.attnSinks = require(model, p + "attn_sinks.weight");
        t.wqA = require(model, p + "attn_q_a.weight");
        t.qANorm = require(model, p + "attn_q_a_norm.weight");
        t.wqB = require(model, p + "attn_q_b.weight");
        t.wkv = require(model, p + "attn_kv.weight");
        t.kvANorm = require(model, p + "attn_kv_a_norm.weight");
        t.woA = require(model, p + "attn_output_a.weight");
        t.woB = require(model, p + "attn_output_b.weight");
        t.hcAttnFn = require(model, p + "hc_attn_fn.weight");
        t.hcAttnBase = require(model, p + "hc_attn_base.weight");
        t.hcAttnScale = require(model, p + "hc_attn_scale.weight");
        t.hcFfnFn = require(model, p + "hc_ffn_fn.weight");
        t.hcFfnBase = require(model, p + "hc_ffn_base.weight");
        t.hcFfnScale = require(model, p + "hc_ffn_scale.weight");
        t.ffnNorm = require(model, p + "ffn_norm.weight");
        t.ffnGateInp = require(model, p + "ffn_gate_inp.weight");
        t.ffnExpProbsB = require(model, p + "exp_probs_b.bias");
        t.ffnGateExps = require(model, p + "ffn_gate_exps.weight");
        t.ffnDownExps = require(model, p + "ffn_down_exps.weight");
        t.ffnUpExps = require(model, p + "ffn_up_exps.weight");
        t.ffnGateShexp = require(model, p + "ffn_gate_shexp.weight");
        t.ffnDownShexp = require(model, p + "ffn_down_shexp.weight");
        t.ffnUpShexp = require(model, p + "ffn_up_shexp.weight");

        if (has_layer(config.kvSource, layer)) {
            t.attnCompKv = require(model, p + "attn_compressor_kv.weight");
            t.attnCompNorm = require(model, p + "attn_compressor_norm.weight");
            if (config.compressRatios[layer] > 1) {
                t.attnCompGate = require(model, p + "attn_compressor_gate.weight");
            }
            t.indexerAttnK = require(model, p + "indexer.attn_k.weight");
            t.indexerKNorm = require(model, p + "indexer.k_norm.weight");
        }
        if (has_layer(config.indexSource, layer)) {
            t.indexerAttnQB = require(model, p + "indexer.attn_q_b.weight");
            t.indexerProj = require(model, p + "indexer.proj.weight");
        }
        if (has_layer(config.engramLayers, layer)) {
            t.engramWkv = require(model, p + "engram_kv.weight");
            t.engramQ = require(model, p + "engram_gate.weight");
        }
    }
    return tensors;
}

void print_tensors(const TensorMap& tensors) {
    int compressor = 0;
    int indexer = 0;
    int engram = 0;
    for (const LayerTensors& layer : tensors.layers) {
        compressor += layer.attnCompKv ? 1 : 0;
        indexer += layer.indexerAttnQB ? 1 : 0;
        engram += layer.engramK ? 1 : 0;
    }
    std::cout << "layers=" << tensors.layers.size()
              << " compressor_layers=" << compressor
              << " indexer_layers=" << indexer
              << " engram_layers=" << engram << "\n";
    std::cout << "token_embd=" << tensors.tokenEmbd->type
              << " output=" << tensors.output->type
              << " engram_table=" << (tensors.engramTable ? tensors.engramTable->type : 0) << "\n";
}

}  // namespace dsv41
