/**
 * V4.1 Engram哈希与查表测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/engram.h"
#include "core/gguf.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <first-shard> <engram>\n", argv[0]);
        return 1;
    }
    gguf::Model model;
    model.add_shards(argv[1]);
    gguf::File engram;
    engram.open(argv[2]);
    dsv41::Config config = dsv41::load_config(*model.files[0]);
    for (int layer : {1, 14}) {
        std::vector<int32_t> ids;
        if (!dsv41::engram_ids(model, config, layer, 13, {}, ids)) {
            std::fprintf(stderr, "engram_ids failed for layer %d\n", layer);
            return 1;
        }
        std::printf("layer=%d ids=", layer);
        for (int32_t id : ids) {
            std::printf("%d ", id);
        }
        std::vector<std::vector<float>> rows;
        if (!dsv41::read_engram_rows(engram, config, layer, ids, rows)) {
            std::fprintf(stderr, "read rows failed for layer %d\n", layer);
            return 1;
        }
        double norm = 0.0;
        for (float v : rows[0]) {
            norm += static_cast<double>(v) * v;
        }
        std::printf("rows=%zu dim=%zu row0norm=%.6f\n", rows.size(), rows[0].size(), std::sqrt(norm));
        std::vector<std::vector<float>> streams(4, std::vector<float>(5120, 0.1f));
        if (!dsv41::apply_engram(model, engram, config, layer, 13, {}, streams)) {
            std::fprintf(stderr, "apply_engram failed for layer %d\n", layer);
            return 1;
        }
        std::printf("apply layer=%d norms=", layer);
        for (const auto& s : streams) {
            double n = 0.0;
            for (float v : s) n += static_cast<double>(v) * v;
            std::printf("%.6f ", std::sqrt(n));
        }
        std::printf("first=%.6f\n", streams[0][0]);
    }
    return 0;
}
