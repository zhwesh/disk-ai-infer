/**
 * V4.1前三层单token输出测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/layer.h"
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
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    std::vector<std::vector<float>> streams;
    std::vector<float> lastPre;
    dsv41::ForwardState state;
    if (!dsv41::layer0(model, 13, streams, &lastPre, &state, 0, &config) ||
        !dsv41::layer_n(model, 1, 13, streams, &lastPre, &state, 0, &config) ||
        !dsv41::layer_n(model, 2, 13, streams, &lastPre, &state, 0, &config)) {
        std::fprintf(stderr, "layer chain failed\n");
        return 1;
    }
    for (size_t s = 0; s < streams.size(); ++s) {
        double sum = 0.0;
        for (float v : streams[s]) sum += static_cast<double>(v) * v;
        std::printf("stream%zu norm=%.9f first=%.9f\n", s, std::sqrt(sum), streams[s][0]);
    }
    std::printf("lastPre=%.9f %.9f %.9f %.9f\n", lastPre[0], lastPre[1], lastPre[2], lastPre[3]);
    return 0;
}
