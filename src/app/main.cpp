/**
 * 单次生成入口：通过运行时接口加载模型并自回归生成。
 */
#include "core/gguf.h"
#include "runtime/model.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <first-shard> <engram|-> [tokens] [prompt]\n", argv[0]);
        return 1;
    }
    infer::ModelOptions options;
    options.firstShard = argv[1];
    options.engramShard = argv[2];
    std::unique_ptr<infer::IModel> model;
    try {
        model = infer::ModelRegistry::create(options);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "模型加载失败: %s\n", error.what());
        return 1;
    }
    if (!model) {
        return 1;
    }
    const infer::ITokenizer& tokenizer = model->tokenizer();
    const int count = argc > 3 ? std::atoi(argv[3]) : 4;
    const bool ignoreEos = std::getenv("DSV41_IGNORE_EOS") != nullptr;
    std::vector<int> prompt{13};
    if (argc > 4) {
        prompt = tokenizer.encode(argv[4]);
        prompt.insert(prompt.begin(), tokenizer.bosId());
        if (prompt.empty()) {
            std::fprintf(stderr, "empty prompt\n");
            return 1;
        }
    }
    int pos = 0;
    int next = 0;
    float nextLogit = 0.0f;
    gguf::reset_io_stats();
    const auto start = std::chrono::steady_clock::now();
    for (int token : prompt) {
        std::vector<float> logits;
        if (!model->forward(token, pos, logits)) {
            std::fprintf(stderr, "forward failed at pos=%d\n", pos);
            return 1;
        }
        next = static_cast<int>(std::max_element(logits.begin(), logits.end()) -
                                logits.begin());
        nextLogit = logits[static_cast<size_t>(next)];
        ++pos;
    }
    std::vector<int> output;
    for (int i = 0; i < count; ++i) {
        if (next == tokenizer.eosId() && !ignoreEos) {
            break;
        }
        output.push_back(next);
        std::printf("pos=%d token=%d logit=%.6f\n", pos, next, nextLogit);
        if (i + 1 < count) {
            std::vector<float> logits;
            if (!model->forward(next, pos, logits)) {
                std::fprintf(stderr, "forward failed at pos=%d\n", pos);
                return 1;
            }
            next = static_cast<int>(std::max_element(logits.begin(), logits.end()) -
                                    logits.begin());
            nextLogit = logits[static_cast<size_t>(next)];
            ++pos;
        }
    }
    std::printf("gpu expert fallbacks=%d\n", model->fallbackCount());
    const std::string report = model->cacheReport();
    if (!report.empty()) {
        std::printf("%s", report.c_str());
    }
    if (argc > 4) {
        std::printf("prompt=%s\n", argv[4]);
        std::printf("output=%s\n", tokenizer.decode(output).c_str());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::printf("elapsed=%.3f s\n", elapsed.count());
    std::printf("io_seconds=%.3f io_read_mb=%.1f\n",
                gguf::read_seconds(), gguf::read_bytes() / (1024.0 * 1024.0));
    if (std::getenv("DSV41_IO_TOP") != nullptr) {
        gguf::dump_read_stats(20);
    }
    return 0;
}
