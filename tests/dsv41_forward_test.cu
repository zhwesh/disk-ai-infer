/**
 * V4.1真实权重前向测试。
 */
#include "models/deepseek v4.1 flash/layer.h"
#include "core/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <first-shard> [layers] [engram]\n", argv[0]);
        return 1;
    }
    const int layers = argc > 2 ? std::atoi(argv[2]) : 40;
    gguf::Model model;
    model.add_shards(argv[1]);
    std::vector<float> logits;
    bool withEngram = argc > 3;
    if (withEngram) {
        gguf::File engram;
        engram.open(argv[3]);
        dsv41::Config config = dsv41::load_config(*model.files[0]);
        if (!dsv41::forward_engram(model, engram, config, 13, {}, layers, logits)) {
            std::fprintf(stderr, "forward with engram failed\n");
            return 1;
        }
    } else if (!dsv41::forward(model, 13, layers, logits)) {
        std::fprintf(stderr, "forward failed\n");
        return 1;
    }
    int best = 0;
    for (int i = 1; i < static_cast<int>(logits.size()); ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    double sum = 0.0;
    for (float v : logits) {
        sum += static_cast<double>(v) * v;
    }
    std::printf("layers=%d engram=%d vocab=%zu argmax=%d logit=%.6f norm=%.6f\n",
                layers, withEngram ? 1 : 0, logits.size(), best, logits[best], std::sqrt(sum));
    return 0;
}
