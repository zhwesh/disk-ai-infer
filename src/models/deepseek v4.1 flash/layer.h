/**
 * V4.1单层计算接口。
 */
#pragma once

#include "models/deepseek v4.1 flash/config.h"
#include "core/gguf.h"

#include <vector>

namespace dsv41 {

/**
 * 压缩注意力行。
 */
struct CompRow {
    std::vector<float> kv;   // 压缩K/V
    std::vector<float> ik;   // indexer键
    int endPos;              // 压缩块末位置
};

/**
 * 单层K/V历史与压缩状态。
 */
struct LayerState {
    std::vector<std::vector<float>> keys;   // 每token的K
    std::vector<std::vector<float>> vals;   // 每token的V
    std::vector<CompRow> comp;              // 已生成压缩行
    std::vector<int> topk;                  // 当前token的indexer选择
    std::vector<std::vector<float>> pendingKv;      // 块内待聚合K/V
    std::vector<std::vector<float>> pendingScore;   // 块内待聚合门控
    int pendingStart = 0;                   // 块起始位置
};

/**
 * 多层K/V状态。
 */
struct ForwardState {
    std::vector<LayerState> layers;
    std::vector<int> candidateBlocks;   // 候选块编号
};

/**
 * 计算V4.1第0层。
 * @param model GGUF模型
 * @param token token编号
 * @param streams 输出4路隐藏状态
 * @returns 成功时返回true
 */
bool layer0(const gguf::Model& model, int token,
            std::vector<std::vector<float>>& streams,
            std::vector<float>* lastPre = nullptr,
            ForwardState* state = nullptr, int pos = 0,
            const Config* config = nullptr);

/**
 * 计算指定层。
 * @param model GGUF模型
 * @param layer 层号
 * @param token token编号，仅第0层使用
 * @param streams 输入输出4路隐藏状态
 * @returns 成功时返回true
 */
bool layer_n(const gguf::Model& model, int layer, int token,
             std::vector<std::vector<float>>& streams,
             std::vector<float>* lastPre = nullptr,
             ForwardState* state = nullptr, int pos = 0,
             const Config* config = nullptr);

/**
 * 计算带Engram的指定层。
 * @param model 主模型
 * @param engram Engram GGUF文件
 * @param config V4.1配置
 * @param layer 层号
 * @param token token编号
 * @param history 历史token
 * @param streams 输入输出4路隐藏状态
 * @returns 成功时返回true
 */
bool layer_n_engram(const gguf::Model& model, const gguf::File& engram,
                    const Config& config, int layer, int token,
                    const std::vector<int>& history,
                    std::vector<std::vector<float>>& streams,
                    std::vector<float>* lastPre = nullptr,
                    ForwardState* state = nullptr, int pos = 0);

/**
 * 返回当前token可见的压缩行编号。
 * @param comp 压缩行
 * @param pos 当前token位置
 * @param rawWindow 原始窗口长度
 * @param selected indexer选择结果，空指针表示全部
 * @returns 可见行编号
 */
std::vector<int> visible_compressed(const std::vector<CompRow>& comp, int pos,
                                    int rawWindow, const std::vector<int>* selected);

/**
 * 计算单层压缩行。
 * @param model GGUF模型
 * @param config V4.1配置
 * @param layer 源层
 * @param pos token位置
 * @param x 注意力输入
 * @param state 层状态
 * @returns 成功时返回true
 */
bool compressor_probe(const gguf::Model& model, const Config& config,
                      int layer, int pos, const std::vector<float>& x,
                      LayerState& state);

/**
 * 计算indexer选择结果。
 * @param model GGUF模型
 * @param config V4.1配置
 * @param layer 层号
 * @param pos token位置
 * @param x 注意力输入
 * @param comp 压缩行
 * @param topK 选择数量
 * @param selected 输出行号
 * @returns 成功时返回true
 */
bool indexer_probe(const gguf::Model& model, const Config& config,
                   int layer, int pos, const std::vector<float>& x,
                   const std::vector<CompRow>& comp, int topK,
                   std::vector<int>& selected,
                   std::vector<int>* candidateBlocks = nullptr,
                   std::vector<int>* pickedBlocks = nullptr);

/**
 * 计算前向输出logits。
 * @param model GGUF模型
 * @param token token编号
 * @param layers 层数
 * @param logits 输出logits
 * @returns 成功时返回true
 */
bool forward(const gguf::Model& model, int token, int layers,
             std::vector<float>& logits);

/**
 * 计算带Engram的前向输出logits。
 * @param model 主模型
 * @param engram Engram GGUF文件
 * @param config V4.1配置
 * @param token token编号
 * @param history 历史token
 * @param layers 层数
 * @param logits 输出logits
 * @returns 成功时返回true
 */
bool forward_engram(const gguf::Model& model, const gguf::File& engram,
                    const Config& config, int token,
                    const std::vector<int>& history, int layers,
                    std::vector<float>& logits);

/**
 * 带K/V状态的单token前向。
 * @param model 主模型
 * @param engram Engram文件，可为空
 * @param config V4.1配置
 * @param token token编号
 * @param history 历史token
 * @param layers 层数
 * @param pos 当前token位置
 * @param state K/V状态
 * @param logits 输出logits
 * @returns 成功时返回true
 */
bool forward_step(const gguf::Model& model, const gguf::File* engram,
                  const Config& config, int token,
                  const std::vector<int>& history, int layers, int pos,
                  ForwardState& state, std::vector<float>& logits);

}  // namespace dsv41
