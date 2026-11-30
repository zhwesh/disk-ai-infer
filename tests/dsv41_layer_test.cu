/**
 * V4.1第0层完整计算测试。
 */
#include "models/deepseek v4.1 flash/layer.h"
#include "models/deepseek v4.1 flash/engram.h"
#include "core/gguf.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <first-shard>\n", argv[0]);
        return 1;
    }
    gguf::Model model;
    model.add_shards(argv[1]);
    std::vector<std::vector<float>> streams;
    std::vector<float> lastPre;
    if (!dsv41::layer0(model, 13, streams, &lastPre)) {
        std::fprintf(stderr, "layer0 failed\n");
        return 1;
    }
    std::printf("streams=%zu hidden=%zu\n", streams.size(), streams[0].size());
    for (size_t s = 0; s < streams.size(); ++s) {
        double sum = 0.0;
        for (float v : streams[s]) {
            sum += static_cast<double>(v) * v;
        }
        std::printf("stream%zu norm=%.6f first=%.7f\n", s, std::sqrt(sum),
                    streams[s][0]);
    }
    if (argc >= 3) {
        gguf::File meta;
        meta.open(argv[1]);
        const dsv41::Config config = dsv41::load_config(meta);
        gguf::File engram;
        engram.open(argv[2]);
        const std::vector<int> history;
        if (!dsv41::layer_n_engram(model, engram, config, 1, 13, history,
                                   streams, &lastPre)) {
            std::fprintf(stderr, "layer1 failed\n");
            return 1;
        }
        std::printf("layer1\n");
        for (size_t s = 0; s < streams.size(); ++s) {
            double sum = 0.0;
            for (float v : streams[s]) {
                sum += static_cast<double>(v) * v;
            }
            std::printf("stream%zu norm=%.6f first=%.7f\n", s, std::sqrt(sum),
                        streams[s][0]);
        }
    }
    return 0;
}
