/**
 * V4.1第0层attention单token测试。
 */
#include "models/deepseek v4.1 flash/config.h"
#include "models/deepseek v4.1 flash/embed.h"
#include "models/deepseek v4.1 flash/linear.h"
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
    std::vector<float> x;
    if (!dsv41::load_token_embedding(model, 13, x)) {
        std::fprintf(stderr, "embedding failed\n");
        return 1;
    }
    std::vector<float> qa, q, kv, sinks, oa, out;
    if (!dsv41::linear(model, "blk.0.attn_q_a.weight", x, qa) ||
        !dsv41::rmsnorm(model, "blk.0.attn_q_a_norm.weight", qa) ||
        !dsv41::linear(model, "blk.0.attn_q_b.weight", qa, q) ||
        !dsv41::linear(model, "blk.0.attn_kv.weight", x, kv) ||
        !dsv41::rmsnorm(model, "blk.0.attn_kv_a_norm.weight", kv) ||
        !dsv41::read_f32(model, "blk.0.attn_sinks.weight", sinks)) {
        std::fprintf(stderr, "attention projection failed\n");
        return 1;
    }
    if (q.size() != 64 * 512 || kv.size() != 512 || sinks.size() != 64) {
        std::fprintf(stderr, "unexpected sizes q=%zu kv=%zu sinks=%zu\n",
                     q.size(), kv.size(), sinks.size());
        return 1;
    }
    std::vector<float> attn(q.size());
    double pmin = 1.0, pmax = 0.0;
    const double scale = 1.0 / std::sqrt(512.0);
    for (int h = 0; h < 64; ++h) {
        double dot = 0.0;
        for (int d = 0; d < 512; ++d) {
            dot += static_cast<double>(q[static_cast<size_t>(h) * 512 + d]) * kv[d];
        }
        const double score = dot * scale;
        const double p = 1.0 / (1.0 + std::exp(static_cast<double>(sinks[h]) - score));
        pmin = std::min(pmin, p);
        pmax = std::max(pmax, p);
        for (int d = 0; d < 512; ++d) {
            attn[static_cast<size_t>(h) * 512 + d] = static_cast<float>(p * kv[d]);
        }
    }
    if (!dsv41::linear_grouped(model, "blk.0.attn_output_a.weight", attn, 8, oa) ||
        !dsv41::linear(model, "blk.0.attn_output_b.weight", oa, out)) {
        std::fprintf(stderr, "output projection failed\n");
        return 1;
    }
    auto norm = [](const std::vector<float>& v) {
        double s = 0.0;
        for (float x : v) s += static_cast<double>(x) * x;
        return std::sqrt(s);
    };
    std::printf("q norm=%.6f kv norm=%.6f attn norm=%.6f oa norm=%.6f out norm=%.6f\n",
                norm(q), norm(kv), norm(attn), norm(oa), norm(out));
    std::printf("sink min=%.6f max=%.6f p min=%.6f max=%.6f\n",
                sinks[0], sinks[63], pmin, pmax);
    std::printf("out[0..4]=%.7f %.7f %.7f %.7f %.7f\n",
                out[0], out[1], out[2], out[3], out[4]);
    return 0;
}
