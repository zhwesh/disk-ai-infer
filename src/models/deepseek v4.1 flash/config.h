/**
 * DeepSeek-V4.1-Flash-1017模型配置。
 */
#pragma once

#include "core/gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

/**
 * V4.1超参数与张量布局参数。
 */
struct Config {
    int nLayer = 0;                 // Transformer层数
    int nEmbd = 0;                  // 隐藏维度
    int nHead = 0;                  // 查询头数
    int nHeadKv = 0;                // KV头数
    int headDim = 0;                // 单头维度
    int qLora = 0;                  // 查询低秩维度
    int oLora = 0;                  // 输出低秩维度
    int oGroups = 0;                // 输出分组数
    int hcMult = 0;                 // 超连接流数
    int hcDim = 0;                  // 超连接隐藏维度
    int hcMixDim = 0;               // 超连接混合维度
    int sinkhornIter = 0;           // Sinkhorn迭代次数
    float hcEps = 0.0f;             // 超连接epsilon
    int nExpert = 0;                // 路由专家数
    int nExpertUsed = 0;            // 每token专家数
    int nExpertShared = 0;          // 共享专家数
    int nFfExp = 0;                 // 单专家FFN维度
    int idxHead = 0;                // indexer头数
    int idxDim = 0;                 // indexer单头维度
    int idxTopK = 0;                // indexer候选数
    int slidingWindow = 0;          // 滑动窗口
    float rmsEps = 0.0f;            // RMSNorm epsilon
    int ropeDim = 0;                // 旋转维度
    float ropeBase = 0.0f;          // 普通RoPE基频
    float compressRopeBase = 0.0f;  // 压缩RoPE基频
    std::string ropeType;           // RoPE缩放类型
    float yarnFactor = 0.0f;        // YaRN缩放因子
    int yarnOrigCtx = 0;            // YaRN原始上下文
    float yarnBetaFast = 32.0f;     // YaRN低维修正参数
    float yarnBetaSlow = 1.0f;      // YaRN高维修正参数
    int engramHeads = 0;            // Engram头数
    int engramDim = 0;              // Engram单头维度
    int engramNgram = 0;            // Engram n-gram长度
    int engramPad = 0;              // Engram填充token
    int candidateSource = -1;       // 候选层来源
    int candidateTopKBlocks = 0;    // 候选块数
    int candidateBlockSize = 0;     // 候选块大小
    float expertScale = 0.0f;       // 专家权重缩放
    bool expertNorm = false;        // 专家权重归一化
    int expertGating = 0;           // 专家门控类型
    std::string expertScoring;      // 专家打分函数
    std::vector<int> compressRatios;   // 每层压缩比
    std::vector<int> kvSource;         // KV压缩源层列表
    std::vector<int> indexSource;      // indexer压缩源层列表
    std::vector<int> kvSourceLayer;    // 每层KV压缩源层
    std::vector<int> topkSourceLayer;  // 每层indexer压缩源层
    std::vector<int> engramLayers;     // Engram层
    std::vector<int64_t> engramRows;   // Engram每层行数
    std::vector<int32_t> engramTokenMap;    // token映射
    std::vector<int64_t> engramPrimes;      // 每头素数模
    std::vector<int64_t> engramOffsets;     // 每头行偏移
    std::vector<int64_t> engramMultipliers; // n-gram乘数
    std::vector<float> swigluExp;      // 专家SwiGLU截断
    std::vector<float> swigluShexp;    // 共享专家SwiGLU截断

    int qDim() const { return nHead * headDim; }
    int kvDim() const { return nHeadKv * headDim; }
    int oIn() const { return oGroups * oLora; }
    int oGroupIn() const { return qDim() / oGroups; }
};

/**
 * 从主分片元数据读取配置。
 * @param file 已打开的首个主分片
 * @returns V4.1配置
 */
Config load_config(const gguf::File& file);

/**
 * 打印配置摘要。
 * @param config 配置
 */
void print_config(const Config& config);

}  // namespace dsv41
