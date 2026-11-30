#include "core/gguf.h"
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/engram.h"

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
    const dsv41::Config config = dsv41::load_config(*model.files[0]);
    const std::vector<int> history = {0,128799,77666,288,9504,482,28,223,2402,343,16801,223,19,15,1457,14,270,4077,270,1990,14,270};
    std::vector<int32_t> ids;
    if (!dsv41::engram_ids(model, config, 14, 850, history, ids)) {
        std::fprintf(stderr, "engram_ids failed\n");
        return 1;
    }
    std::printf("ids=%zu\n", ids.size());
    std::vector<std::vector<float>> rows;
    if (!dsv41::read_engram_rows(engram, config, 14, ids, rows)) {
        std::fprintf(stderr, "read rows failed\n");
        return 1;
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        size_t bad = 0;
        for (float v : rows[i]) bad += std::isfinite(v) ? 0 : 1;
        std::printf("row=%zu id=%d bad=%zu first=%.9g\n", i, ids[i], bad, rows[i][0]);
    }
    return 0;
}
