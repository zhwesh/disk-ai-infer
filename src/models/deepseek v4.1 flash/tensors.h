/**
 * DeepSeek-V4.1-Flash-1017张量索引。
 */
#pragma once

#include "models/deepseek v4.1 flash/config.h"
#include "core/gguf.h"

#include <vector>

namespace dsv41 {

/**
 * 单层张量指针集合。
 */
struct LayerTensors {
    const gguf::TensorInfo* attnNorm = nullptr;
    const gguf::TensorInfo* attnSinks = nullptr;
    const gguf::TensorInfo* wqA = nullptr;
    const gguf::TensorInfo* qANorm = nullptr;
    const gguf::TensorInfo* wqB = nullptr;
    const gguf::TensorInfo* wkv = nullptr;
    const gguf::TensorInfo* kvANorm = nullptr;
    const gguf::TensorInfo* woA = nullptr;
    const gguf::TensorInfo* woB = nullptr;
    const gguf::TensorInfo* hcAttnFn = nullptr;
    const gguf::TensorInfo* hcAttnBase = nullptr;
    const gguf::TensorInfo* hcAttnScale = nullptr;
    const gguf::TensorInfo* hcFfnFn = nullptr;
    const gguf::TensorInfo* hcFfnBase = nullptr;
    const gguf::TensorInfo* hcFfnScale = nullptr;
    const gguf::TensorInfo* ffnNorm = nullptr;
    const gguf::TensorInfo* ffnGateInp = nullptr;
    const gguf::TensorInfo* ffnExpProbsB = nullptr;
    const gguf::TensorInfo* ffnGateExps = nullptr;
    const gguf::TensorInfo* ffnDownExps = nullptr;
    const gguf::TensorInfo* ffnUpExps = nullptr;
    const gguf::TensorInfo* ffnGateShexp = nullptr;
    const gguf::TensorInfo* ffnDownShexp = nullptr;
    const gguf::TensorInfo* ffnUpShexp = nullptr;
    const gguf::TensorInfo* attnCompKv = nullptr;
    const gguf::TensorInfo* attnCompNorm = nullptr;
    const gguf::TensorInfo* attnCompGate = nullptr;
    const gguf::TensorInfo* indexerAttnK = nullptr;
    const gguf::TensorInfo* indexerKNorm = nullptr;
    const gguf::TensorInfo* indexerAttnQB = nullptr;
    const gguf::TensorInfo* indexerProj = nullptr;
    const gguf::TensorInfo* engramK = nullptr;
    const gguf::TensorInfo* engramQ = nullptr;
    const gguf::TensorInfo* engramWkv = nullptr;
};

/**
 * 全模型张量索引。
 */
struct TensorMap {
    const gguf::TensorInfo* tokenEmbd = nullptr;
    const gguf::TensorInfo* outputNorm = nullptr;
    const gguf::TensorInfo* output = nullptr;
    const gguf::TensorInfo* engramTable = nullptr;
    const gguf::TensorInfo* engramTokenMap = nullptr;
    const gguf::TensorInfo* engramPrimes = nullptr;
    const gguf::TensorInfo* engramOffsets = nullptr;
    const gguf::TensorInfo* engramMultipliers = nullptr;
    std::vector<LayerTensors> layers;
};

/**
 * 建立张量索引并校验必需张量。
 * @param model 主模型分片集合
 * @param engram 独立Engram文件，可为空
 * @param config 模型配置
 * @returns 张量索引
 */
TensorMap load_tensors(const gguf::Model& model, const gguf::File* engram, const Config& config);

/**
 * 打印张量索引摘要。
 * @param tensors 张量索引
 */
void print_tensors(const TensorMap& tensors);

}  // namespace dsv41
