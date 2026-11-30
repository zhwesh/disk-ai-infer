/**
 * 推理运行时采样器。
 */
#pragma once

#include <random>
#include <vector>

namespace infer {

/**
 * 采样参数。
 */
struct SamplerConfig {
    float temperature = 0.0f;      // 温度，<=0时为argmax
    float topP = 1.0f;             // 核采样阈值
    float repetitionPenalty = 1.0f;   // 重复惩罚，1.0为关闭
    int repetitionWindow = 64;     // 重复惩罚窗口
};

/**
 * 从logits采样一个token。
 * @param logits 模型输出
 * @param config 采样参数
 * @param rng 随机数引擎
 * @param recent 最近token，可为空
 * @returns 采样结果
 */
int sampleToken(const std::vector<float>& logits, const SamplerConfig& config,
                std::mt19937& rng, const std::vector<int>* recent = nullptr);

/**
 * 从logits采样一个token，并抑制EOS。
 * @param logits 模型输出
 * @param config 采样参数
 * @param rng 随机数引擎
 * @param recent 最近token，可为空
 * @returns 采样结果
 */
int sampleTokenWithoutEos(const std::vector<float>& logits, const SamplerConfig& config,
                          std::mt19937& rng, const std::vector<int>* recent = nullptr);

}  // namespace infer
