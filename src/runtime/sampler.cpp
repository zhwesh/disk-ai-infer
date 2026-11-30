/**
 * 推理运行时采样器实现。
 */
#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace infer {
namespace {

/**
 * 对最近token施加重复惩罚。
 * @param logits logits缓冲
 * @param recent 最近token
 * @param config 采样参数
 */
void applyRepetitionPenalty(std::vector<float>& logits, const std::vector<int>* recent,
                            const SamplerConfig& config) {
    if (recent == nullptr || config.repetitionPenalty == 1.0f ||
        config.repetitionWindow <= 0 || logits.empty()) {
        return;
    }
    const size_t begin =
        recent->size() > static_cast<size_t>(config.repetitionWindow)
            ? recent->size() - static_cast<size_t>(config.repetitionWindow)
            : 0;
    for (size_t i = begin; i < recent->size(); ++i) {
        const int token = (*recent)[i];
        if (token < 0 || static_cast<size_t>(token) >= logits.size()) {
            continue;
        }
        float& value = logits[static_cast<size_t>(token)];
        value = value > 0.0f ? value / config.repetitionPenalty
                             : value * config.repetitionPenalty;
    }
}

/**
 * 按温度与top-p采样。
 * @param logits logits
 * @param config 采样参数
 * @param rng 随机数引擎
 * @returns token编号
 */
int sampleImpl(const std::vector<float>& logits, const SamplerConfig& config,
               std::mt19937& rng) {
    if (logits.empty()) {
        return 1;
    }
    if (config.temperature <= 0.0f) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) -
                                logits.begin());
    }
    std::vector<int> order(logits.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return logits[static_cast<size_t>(a)] >
                                         logits[static_cast<size_t>(b)]; });
    const float maxLogit = logits[static_cast<size_t>(order[0])];
    std::vector<double> probs(order.size());
    double total = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
        const double value =
            std::exp(static_cast<double>(logits[static_cast<size_t>(order[i])] - maxLogit) /
                     static_cast<double>(config.temperature));
        probs[i] = value;
        total += value;
    }
    for (double& value : probs) {
        value /= total;
    }
    size_t keep = probs.size();
    if (config.topP > 0.0f && config.topP < 1.0f) {
        double cumulative = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cumulative += probs[i];
            if (cumulative >= static_cast<double>(config.topP)) {
                keep = i + 1;
                break;
            }
        }
    }
    double mass = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        mass += probs[i];
    }
    std::uniform_real_distribution<double> dist(0.0, mass);
    const double pick = dist(rng);
    double cumulative = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        cumulative += probs[i];
        if (pick <= cumulative) {
            return order[i];
        }
    }
    return order[keep - 1];
}

}  // namespace

int sampleToken(const std::vector<float>& logits, const SamplerConfig& config,
                std::mt19937& rng, const std::vector<int>* recent) {
    std::vector<float> adjusted = logits;
    applyRepetitionPenalty(adjusted, recent, config);
    return sampleImpl(adjusted, config, rng);
}

int sampleTokenWithoutEos(const std::vector<float>& logits, const SamplerConfig& config,
                          std::mt19937& rng, const std::vector<int>* recent) {
    std::vector<float> adjusted = logits;
    applyRepetitionPenalty(adjusted, recent, config);
    if (adjusted.size() > 1) {
        adjusted[1] = -std::numeric_limits<float>::infinity();
    }
    return sampleImpl(adjusted, config, rng);
}

}  // namespace infer
