/**
 * V4.1第0层双token状态测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/layer.h"
#include "core/gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <first-shard> [token0] [token1]\n", argv[0]);
        return 1;
    }
    const int token0 = argc > 2 ? std::atoi(argv[2]) : 13;
    const int token1 = argc > 3 ? std::atoi(argv[3]) : 438;
    gguf::Model model;
    model.add_shards(argv[1]);
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    dsv41::ForwardState state;
    std::vector<std::vector<float>> streams;
    std::vector<float> lastPre;
    const int tokens[2] = {token0, token1};
    for (int pos = 0; pos < 2; ++pos) {
        if (!dsv41::layer0(model, tokens[pos], streams, &lastPre, &state, pos, &config)) {
            std::fprintf(stderr, "layer0 failed at pos=%d\n", pos);
            return 1;
        }
        for (size_t s = 0; s < streams.size(); ++s) {
            double sum = 0.0;
            for (float v : streams[s]) sum += static_cast<double>(v) * v;
            std::printf("pos=%d stream%zu norm=%.9f first=%.9f\n", pos, s,
                        std::sqrt(sum), streams[s][0]);
        }
    }
    return 0;
}
