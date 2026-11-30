/**
 * V4.1第0层q_lora投影验证。
 */
#include "models/deepseek v4.1 flash/embed.h"
#include "models/deepseek v4.1 flash/linear.h"
#include "core/gguf.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dsv41-qproj-test <first-shard> [token]\n");
        return 1;
    }
    const int token = argc > 2 ? std::atoi(argv[2]) : 13;
    gguf::Model model;
    model.add_shards(argv[1]);
    std::vector<float> x;
    if (!dsv41::load_token_embedding(model, token, x)) {
        std::fprintf(stderr, "embedding failed\n");
        return 1;
    }
    std::vector<float> qa;
    if (!dsv41::linear(model, "blk.0.attn_q_a.weight", x, qa)) {
        std::fprintf(stderr, "q_a failed\n");
        return 1;
    }
    if (!dsv41::rmsnorm(model, "blk.0.attn_q_a_norm.weight", qa, 1e-6f)) {
        std::fprintf(stderr, "q_a_norm failed\n");
        return 1;
    }
    std::vector<float> q;
    if (!dsv41::linear(model, "blk.0.attn_q_b.weight", qa, q)) {
        std::fprintf(stderr, "q_b failed\n");
        return 1;
    }
    double qaNorm = 0.0;
    double qNorm = 0.0;
    for (float v : qa) qaNorm += static_cast<double>(v) * v;
    for (float v : q) qNorm += static_cast<double>(v) * v;
    std::printf("q_a dim=%zu norm=%.6f q dim=%zu norm=%.6f\n",
                qa.size(), std::sqrt(qaNorm), q.size(), std::sqrt(qNorm));
    std::printf("q[0..4]=%.7f %.7f %.7f %.7f %.7f\n", q[0], q[1], q[2], q[3], q[4]);
    return 0;
}
