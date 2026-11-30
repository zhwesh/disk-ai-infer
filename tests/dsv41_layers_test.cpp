/**
 * V4.1前N层单token输出测试。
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
        std::fprintf(stderr, "usage: %s <first-shard> [layers]\n", argv[0]);
        return 1;
    }
    const int layers = argc > 2 ? std::atoi(argv[2]) : 5;
    gguf::Model model;
    model.add_shards(argv[1]);
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    std::vector<std::vector<float>> streams;
    std::vector<float> lastPre;
    dsv41::ForwardState state;
    for (int layer = 0; layer < layers; ++layer) {
        const bool ok = layer == 0
            ? dsv41::layer0(model, 13, streams, &lastPre, &state, 0, &config)
            : dsv41::layer_n(model, layer, 13, streams, &lastPre, &state, 0, &config);
        if (!ok) {
            std::fprintf(stderr, "layer %d failed\n", layer);
            return 1;
        }
    }
    for (size_t s = 0; s < streams.size(); ++s) {
        double sum = 0.0;
        for (float v : streams[s]) sum += static_cast<double>(v) * v;
        std::printf("layer%d stream%zu norm=%.9f first=%.9f\n", layers - 1, s,
                    std::sqrt(sum), streams[s][0]);
    }
    return 0;
}
