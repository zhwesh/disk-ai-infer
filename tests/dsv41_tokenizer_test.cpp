/**
 * DeepSeek-V4.1分词器测试。
 */
#include "models/deepseek v4.1 flash/tokenizer.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dsv41-tokenizer-test <first-shard>\n");
        return 1;
    }
    gguf::File file;
    file.open(argv[1]);
    dsv41::Tokenizer tokenizer;
    if (!tokenizer.load(file)) {
        std::fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }
    struct Case {
        const char* text;
        std::vector<int> ids;
    };
    const std::vector<Case> cases = {
        {"Hello", {19923}},
        {"Hello, world", {19923, 14, 2058}},
        {"Hello\nworld", {19923, 201, 29616}},
        {"你好，世界", {30594, 303, 3427}},
    };
    const std::vector<std::pair<int, std::string>> specials = {
        {0, "<｜begin▁of▁sentence｜>"},
        {128821, "<think>"},
        {128822, "</think>"},
        {128803, "<｜User｜>"},
        {128804, "<｜Assistant｜>"},
    };
    for (const auto& item : specials) {
        const std::string text = tokenizer.token_text(item.first);
        if (text != item.second) {
            std::fprintf(stderr, "special token mismatch id=%d text=%s\n",
                         item.first, text.c_str());
            return 1;
        }
        std::printf("special=%d text=%s\n", item.first, text.c_str());
    }
    for (const auto& item : cases) {
        const auto ids = tokenizer.encode(item.text);
        if (ids != item.ids) {
            std::fprintf(stderr, "mismatch text=%s\n", item.text);
            for (int id : ids) std::fprintf(stderr, "%d ", id);
            std::fprintf(stderr, "\n");
            return 1;
        }
        const std::string decoded = tokenizer.decode(ids);
        if (decoded != item.text) {
            std::fprintf(stderr, "decode mismatch text=%s\n", item.text);
            return 1;
        }
        std::printf("text=%s ids=%zu decode=ok\n", item.text, ids.size());
    }
    std::printf("dsv41 tokenizer test ok\n");
    return 0;
}
