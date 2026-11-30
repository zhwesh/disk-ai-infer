#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/layer.h"
#include "core/gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <first-shard>\n", argv[0]);
        return 1;
    }
    gguf::Model model;
    model.add_shards(argv[1]);
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    dsv41::LayerState state;
    std::vector<float> x0(5120), x1(5120);
    for (int i = 0; i < 5120; ++i) {
        x0[i] = std::sin(0.01f * i) + 0.5f * std::cos(0.02f * i);
        x1[i] = std::cos(0.013f * i) - 0.25f * std::sin(0.007f * i);
    }
    if (argc > 2 && std::string(argv[2]) == "--long") {
        dsv41::LayerState longState;
        for (int pos = 0; pos < 200; ++pos) {
            std::vector<float> x(5120);
            for (int i = 0; i < 5120; ++i) {
                x[i] = std::sin(0.001f * (pos + 1) * (i + 1));
            }
            if (!dsv41::compressor_probe(model, config, 2, pos, x, longState)) {
                std::fprintf(stderr, "long probe failed at %d\n", pos);
                return 1;
            }
        }
        const std::vector<int> visible =
            dsv41::visible_compressed(longState.comp, 200, config.slidingWindow, nullptr);
        std::printf("long comp=%zu visible=%zu window=%d\n",
                    longState.comp.size(), visible.size(), config.slidingWindow);
        if (longState.comp.empty() || visible.size() != longState.comp.size()) {
            return 1;
        }
        return 0;
    }
    const int layer = argc > 2 ? std::atoi(argv[2]) : 2;
    const bool two = layer < 20;
    if (!dsv41::compressor_probe(model, config, layer, 0, x0, state) ||
        (two && !dsv41::compressor_probe(model, config, layer, 1, x1, state))) {
        std::fprintf(stderr, "probe failed\n");
        return 1;
    }
    std::printf("comp=%zu pending=%zu start=%d\n", state.comp.size(),
                state.pendingKv.size(), state.pendingStart);
    for (const auto& row : state.comp) {
        double sum = 0.0;
        for (float v : row.kv) sum += static_cast<double>(v) * v;
        std::printf("end=%d norm=%.9f first=%.9f %.9f %.9f %.9f\n",
                    row.endPos, std::sqrt(sum / row.kv.size()),
                    row.kv[0], row.kv[1], row.kv[2], row.kv[3]);
    }
    return 0;
}
