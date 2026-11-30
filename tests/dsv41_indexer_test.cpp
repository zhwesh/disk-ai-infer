/**
 * V4.1 indexer top-k测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/embed.h"
#include "models/deepseek v4.1 flash/layer.h"
#include "core/gguf.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <first-shard>\n", argv[0]);
        return 2;
    }
    gguf::Model model;
    if (!model.add_shards(argv[1])) {
        std::fprintf(stderr, "load shards failed\n");
        return 1;
    }
    dsv41::Config config = dsv41::load_config(*model.files[0]);
    std::vector<float> x;
    if (!dsv41::load_token_embedding(model, 13, x)) {
        std::fprintf(stderr, "embed failed\n");
        return 1;
    }
    dsv41::LayerState state;
    for (int pos = 0; pos < 4; ++pos) {
        if (!dsv41::compressor_probe(model, config, 2, pos, x, state)) {
            std::fprintf(stderr, "compressor failed at %d\n", pos);
            return 1;
        }
    }
    std::vector<int> selected;
    if (!dsv41::indexer_probe(model, config, 2, 4, x, state.comp, 1, selected) ||
        selected.size() != 1) {
        std::fprintf(stderr, "indexer failed: selected=%zu\n", selected.size());
        return 1;
    }
    std::printf("comp=%zu selected=%d\n", state.comp.size(), selected[0]);

    dsv41::LayerState cand;
    for (int pos = 0; pos < 48; ++pos) {
        if (!dsv41::compressor_probe(model, config, 2, pos, x, cand)) {
            std::fprintf(stderr, "candidate compressor failed at %d\n", pos);
            return 1;
        }
    }
    if (cand.comp.size() != 24) {
        std::fprintf(stderr, "candidate comp=%zu\n", cand.comp.size());
        return 1;
    }
    dsv41::Config ccfg = config;
    ccfg.candidateSource = 2;
    ccfg.candidateBlockSize = 8;
    ccfg.candidateTopKBlocks = 1;
    std::vector<int> blocks;
    if (!dsv41::indexer_probe(model, ccfg, 2, 48, x, cand.comp, 512,
                              selected, nullptr, &blocks) ||
        blocks.size() != 1 || blocks[0] != 2 || selected.size() != 24) {
        std::fprintf(stderr, "candidate pick failed: blocks=%zu selected=%zu\n",
                     blocks.size(), selected.size());
        return 1;
    }
    if (!dsv41::indexer_probe(model, ccfg, 2, 48, x, cand.comp, 512,
                              selected, &blocks, nullptr) ||
        selected.size() != 8 || selected.front() != 16) {
        std::fprintf(stderr, "candidate filter failed: selected=%zu\n",
                     selected.size());
        return 1;
    }
    std::printf("candidate block=%d selected=%zu\n", blocks[0], selected.size());
    return 0;
}
