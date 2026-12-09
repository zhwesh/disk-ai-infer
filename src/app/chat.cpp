#include "core/gguf.h"
#include "runtime/model.h"
#include "runtime/sampler.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <locale.h>
#include <memory>
#include <random>
#include <readline/history.h>
#include <readline/readline.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

/**
 * 将秒数格式化为分秒字符串。
 * @param seconds 秒数
 * @returns 形如00分12秒的字符串
 */
std::string formatDuration(double seconds) {
    const int total = static_cast<int>(std::llround(seconds));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d分%02d秒", total / 60, total % 60);
    return std::string(buf);
}

/**
 * 后台打印推理计时。
 */
class Progress {
public:
    void start() {
        if (!isatty(fileno(stderr))) {
            return;
        }
        start_ = std::chrono::steady_clock::now();
        stop_.store(false);
        thread_ = std::thread([this]() {
            while (!stop_.load()) {
                const double seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_).count();
                std::fprintf(stderr, "\r推理中 %s", formatDuration(seconds).c_str());
                std::fflush(stderr);
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        });
    }

    void stop() {
        stop_.store(true);
        if (thread_.joinable()) {
            thread_.join();
        }
        if (isatty(fileno(stderr))) {
            std::fprintf(stderr, "\r%*s\r", 32, "");
            std::fflush(stderr);
        }
    }

private:
    std::atomic<bool> stop_{false};
    std::chrono::steady_clock::time_point start_{};
    std::thread thread_;
};

/**
 * 缓存统计快照。
 */
using CacheSnapshot = infer::CacheCounters;

/**
 * 读取当前缓存统计。
 * @param model 模型
 * @returns 统计快照
 */
CacheSnapshot snapshot(const infer::IModel& model) {
    return model.cacheCounters();
}

/**
 * 计算两个快照的增量。
 * @param before 起始快照
 * @param after 结束快照
 * @returns 增量统计
 */
CacheSnapshot delta(const CacheSnapshot& before, const CacheSnapshot& after) {
    CacheSnapshot s;
    s.hits = after.hits - before.hits;
    s.misses = after.misses - before.misses;
    s.expertHits = after.expertHits - before.expertHits;
    s.expertMisses = after.expertMisses - before.expertMisses;
    return s;
}

/**
 * 计算命中率。
 * @param hits 命中数
 * @param misses 未命中数
 * @returns 百分比；无访问时返回负值
 */
double hitRate(size_t hits, size_t misses) {
    if (hits + misses == 0) {
        return -1.0;
    }
    return 100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses);
}

/**
 * 打印命中率。
 * @param label 标签
 * @param hits 命中数
 * @param misses 未命中数
 */
void printRate(const char* label, size_t hits, size_t misses) {
    const double rate = hitRate(hits, misses);
    if (rate < 0.0) {
        std::printf("%s --", label);
    } else {
        std::printf("%s %.1f%%", label, rate);
    }
}

/**
 * 打印一次对话统计。
 * @param totalSeconds 总耗时
 * @param prefillSeconds 首token耗时
 * @param decodeSeconds 解码耗时
 * @param promptTokens 提示token数
 * @param generatedTokens 生成token数
 * @param contextTokens 上下文token数
 * @param maxContext 上下文上限
 * @param cache 本轮缓存增量
 */
void printStats(double totalSeconds, double prefillSeconds, double decodeSeconds,
                int promptTokens, int generatedTokens, int contextTokens,
                int maxContext, const CacheSnapshot& cache,
                uint64_t readBytes, double readSeconds) {
    const int decodeTokens = generatedTokens > 1 ? generatedTokens - 1 : 0;
    const double decodeRate = decodeSeconds > 0.0 && decodeTokens > 0
                                  ? static_cast<double>(decodeTokens) / decodeSeconds
                                  : 0.0;
    const double totalRate = totalSeconds > 0.0
                                 ? static_cast<double>(generatedTokens) / totalSeconds
                                 : 0.0;
    std::printf("用时 %s，首token %s\n", formatDuration(totalSeconds).c_str(),
                formatDuration(prefillSeconds).c_str());
    std::printf("提示 %d tokens，生成 %d tokens，上下文 %d / %d tokens\n",
                promptTokens, generatedTokens, contextTokens, maxContext);
    if (decodeTokens > 0) {
        std::printf("解码 %.2f tok/s，总吞吐 %.2f tok/s\n", decodeRate, totalRate);
    } else {
        std::printf("解码 --，总吞吐 %.2f tok/s\n", totalRate);
    }
    std::printf("I/O 读取 %.1f MB，读写耗时 %.1f s\n",
                static_cast<double>(readBytes) / (1024.0 * 1024.0), readSeconds);
    printRate("缓存命中率", cache.hits, cache.misses);
    printRate("，专家", cache.expertHits, cache.expertMisses);
    std::printf("\n");
}

/**
 * 判断字符串是否为退出命令。
 * @param line 输入
 * @returns 是否退出
 */

/**
 * 返回指定字节位置前一个UTF-8码点的起始位置。
 * @param point 当前字节位置
 * @returns 前一个码点起始位置
 */
int utf8Prev(int point) {
    if (point <= 0) {
        return 0;
    }
    int i = point - 1;
    while (i > 0 && (static_cast<unsigned char>(rl_line_buffer[i]) & 0xC0) == 0x80) {
        --i;
    }
    return i;
}

/**
 * 返回指定字节位置后一个UTF-8码点的结束位置。
 * @param point 当前字节位置
 * @returns 后一个码点结束位置
 */
int utf8Next(int point) {
    if (point >= rl_end) {
        return rl_end;
    }
    int i = point + 1;
    while (i < rl_end && (static_cast<unsigned char>(rl_line_buffer[i]) & 0xC0) == 0x80) {
        ++i;
    }
    return i;
}

/**
 * 删除光标前一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8Rubout(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point <= 0) {
        rl_ding();
        return 0;
    }
    const int start = utf8Prev(rl_point);
    const int bytes = rl_point - start;
    std::memmove(rl_line_buffer + start, rl_line_buffer + rl_point,
                 static_cast<size_t>(rl_end - rl_point + 1));
    rl_point = start;
    rl_end -= bytes;
    rl_redisplay();
    return 0;
}

/**
 * 光标前移一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8BackwardChar(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point <= 0) {
        rl_ding();
        return 0;
    }
    rl_point = utf8Prev(rl_point);
    rl_redisplay();
    return 0;
}

/**
 * 光标后移一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8ForwardChar(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point >= rl_end) {
        rl_ding();
        return 0;
    }
    rl_point = utf8Next(rl_point);
    rl_redisplay();
    return 0;
}

/**
 * 删除光标处一个UTF-8字符。
 * @param count 重复次数，未使用
 * @param key 按键，未使用
 * @returns 0
 */
int utf8DeleteChar(int count, int key) {
    (void)count;
    (void)key;
    if (rl_point >= rl_end) {
        rl_ding();
        return 0;
    }
    const int end = utf8Next(rl_point);
    const int bytes = end - rl_point;
    std::memmove(rl_line_buffer + rl_point, rl_line_buffer + end,
                 static_cast<size_t>(rl_end - end + 1));
    rl_end -= bytes;
    rl_redisplay();
    return 0;
}

/**
 * 绑定UTF-8感知的行编辑按键。
 */
void bindUtf8Editing() {
    rl_bind_key('\177', utf8Rubout);
    rl_bind_key('\b', utf8Rubout);
    rl_bind_keyseq("\\e[D", utf8BackwardChar);
    rl_bind_keyseq("\\e[C", utf8ForwardChar);
    rl_bind_keyseq("\\e[3~", utf8DeleteChar);
}

bool isExit(const std::string& line) {
    return line == "/exit" || line == "/quit" || line == "exit" || line == "quit";
}

/**
 * 打印交互帮助。
 */
void printHelp() {
    std::printf("命令：\n");
    std::printf("  /help    显示帮助\n");
    std::printf("  /reset   清空对话上下文\n");
    std::printf("  /exit    退出\n");
    std::printf("直接输入文本开始对话。文本提示会自动加入BOS。\n");
    std::printf("缓存命中率为显存专家/attention/张量/output/Engram缓存的本轮增量。\n");
}

}  // namespace

int main(int argc, char** argv) {
    setlocale(LC_ALL, "");
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <first-shard> <engram|->\n", argv[0]);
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

    int maxNew = 64;
    if (const char* value = std::getenv("DSV41_CHAT_MAX")) {
        maxNew = std::atoi(value);
    }
    if (maxNew < 1) {
        maxNew = 1;
    }
    infer::SamplerConfig samplerConfig;
    samplerConfig.temperature = 0.0f;   // 低比特权重贪心更稳定
    if (const char* value = std::getenv("DSV41_CHAT_TEMP")) {
        samplerConfig.temperature = static_cast<float>(std::atof(value));
    }
    if (const char* value = std::getenv("DSV41_CHAT_TOP_P")) {
        samplerConfig.topP = static_cast<float>(std::atof(value));
    }
    if (const char* value = std::getenv("DSV41_CHAT_REP")) {
        samplerConfig.repetitionPenalty = static_cast<float>(std::atof(value));
    }
    if (const char* value = std::getenv("DSV41_CHAT_REP_WINDOW")) {
        samplerConfig.repetitionWindow = std::atoi(value);
    }
    std::mt19937 rng(0x5eed1234u);
    int maxContext = 4096;
    if (const char* value = std::getenv("DSV41_CHAT_CTX")) {
        maxContext = std::atoi(value);
        if (maxContext < 256) {
            maxContext = 256;
        }
    }

    int pos = 0;

    std::printf("DeepSeek-V4.1-Flash-1017终端对话\n");
    std::printf("模型：%s\n", argv[1]);
    std::printf("上下文上限：%d tokens；单轮最大生成：%d tokens；temperature=%.2f top_p=%.2f\n",
                maxContext, maxNew, samplerConfig.temperature, samplerConfig.topP);
    printHelp();
    std::printf("\n");

    bindUtf8Editing();
    std::string line;
    while (true) {
        char* input = readline("用户> ");
        if (input == nullptr) {
            break;
        }
        line = input;
        std::free(input);
        if (!line.empty()) {
            add_history(line.c_str());
        }
        const size_t begin = line.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) {
            continue;
        }
        const size_t inputEnd = line.find_last_not_of(" \t\r\n");
        line = line.substr(begin, inputEnd - begin + 1);

        if (isExit(line)) {
            break;
        }
        if (line == "/help") {
            printHelp();
            continue;
        }
        if (line == "/reset") {
            model->reset();
            pos = 0;
            std::printf("上下文已清空。\n\n");
            continue;
        }

        const bool thinking = std::getenv("DSV41_CHAT_THINK") != nullptr;
        const bool plainPrompt = std::getenv("DSV41_CHAT_PLAIN") != nullptr;
        const bool instructionPrompt = std::getenv("DSV41_CHAT_INSTRUCTION") != nullptr;
        infer::ChatOptions chatOptions;
        chatOptions.firstTurn = (pos == 0);
        chatOptions.thinking = thinking;
        chatOptions.noTag = std::getenv("DSV41_CHAT_NOTAG") != nullptr;
        chatOptions.mode = instructionPrompt ? infer::ChatMode::Instruction
                           : plainPrompt    ? infer::ChatMode::Plain
                                            : infer::ChatMode::Special;
        if (const char* envSystem = std::getenv("DSV41_CHAT_SYSTEM")) {
            chatOptions.system = envSystem;
        }
        if (const char* primer = std::getenv("DSV41_CHAT_PRIMER")) {
            chatOptions.primer = primer;
        }
        if (const char* envEffort = std::getenv("DSV41_CHAT_EFFORT")) {
            chatOptions.effort = std::atoi(envEffort);
        }
        const std::vector<infer::ChatMessage> messages = {{"user", line}};
        const std::vector<int> prompt =
            model->chatTemplate().build(messages, chatOptions, tokenizer);
        if (prompt.empty()) {
            std::printf("输入无法编码。\n\n");
            continue;
        }
        if (pos + static_cast<int>(prompt.size()) >= maxContext) {
            std::printf("上下文已满，请使用/reset清空。\n\n");
            continue;
        }

        const CacheSnapshot before = snapshot(*model);
        const uint64_t turnReadBefore = gguf::read_bytes();
        const double turnReadSecondsBefore = gguf::read_seconds();
        const auto turnStart = std::chrono::steady_clock::now();
        Progress progress;
        progress.start();

        int next = 0;
        float nextLogit = 0.0f;
        std::vector<float> lastLogits;
        bool failed = false;
        const auto prefillStart = std::chrono::steady_clock::now();
        size_t prefillDone = 0;
        for (int token : prompt) {
            std::vector<float> logits;
            if (!model->forward(token, pos, logits)) {
                std::printf("前向失败：pos=%d\n", pos);
                failed = true;
                break;
            }
            lastLogits = logits;
            ++pos;
            ++prefillDone;
        }
        if (failed) {
            progress.stop();
            continue;
        }
        bool hasContent = false;
        next = infer::sampleTokenWithoutEos(lastLogits, samplerConfig, rng);
        nextLogit = lastLogits.empty() ? 0.0f : lastLogits[static_cast<size_t>(next)];
        const auto prefillEnd = std::chrono::steady_clock::now();
        progress.stop();
        if (std::getenv("DSV41_CHAT_DEBUG") != nullptr) {
            std::vector<int> order(lastLogits.size());
            for (size_t i = 0; i < order.size(); ++i) {
                order[i] = static_cast<int>(i);
            }
            std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                              [&](int a, int b) { return lastLogits[a] > lastLogits[b]; });
            std::fprintf(stderr, "prompt ids:");
            for (int id : prompt) {
                std::fprintf(stderr, " %d", id);
            }
            std::fprintf(stderr, "\nnext=%d(%s) logit=%.4f\ntop5:", next,
                         tokenizer.decode({next}).c_str(), nextLogit);
            for (int i = 0; i < 5; ++i) {
                const int id = order[i];
                std::fprintf(stderr, " %d(%s)=%.4f", id,
                             tokenizer.decode({id}).c_str(), lastLogits[id]);
            }
            std::fprintf(stderr, "\n");
        }

        std::vector<int> output;
        auto lastTokenTime = prefillEnd;
        std::printf("助手> ");
        std::fflush(stdout);
        std::string printed;
        while (static_cast<int>(output.size()) < maxNew && pos < maxContext) {
            if (next == 1) {
                if (hasContent) {
                    break;
                }
                next = infer::sampleTokenWithoutEos(lastLogits, samplerConfig, rng);
            }
            output.push_back(next);
            const std::string piece = tokenizer.decode({next});
            const std::string full = tokenizer.decode(output);
            if (full.size() > printed.size() && full.compare(0, printed.size(), printed) == 0) {
                std::fwrite(full.data() + printed.size(), 1, full.size() - printed.size(), stdout);
                std::fflush(stdout);
            }
            printed = full;
            for (unsigned char ch : piece) {
                if (!std::isspace(ch)) {
                    hasContent = true;
                    break;
                }
            }
            lastTokenTime = std::chrono::steady_clock::now();
            if (pos + 1 >= maxContext) {
                break;
            }
            std::vector<float> logits;
            if (!model->forward(next, pos, logits)) {
                std::printf("前向失败：pos=%d\n", pos);
                failed = true;
                break;
            }
            ++pos;
            next = hasContent
                       ? infer::sampleToken(logits, samplerConfig, rng)
                       : infer::sampleTokenWithoutEos(logits, samplerConfig, rng);
            nextLogit = logits.empty() ? 0.0f : logits[static_cast<size_t>(next)];
            if (std::getenv("DSV41_CHAT_DEBUG") != nullptr && !logits.empty()) {
                std::vector<int> order(logits.size());
                for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
                std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                                  [&](int a, int b) { return logits[a] > logits[b]; });
                std::fprintf(stderr, "step pos=%d next=%d(%s) logit=%.4f top5:", pos, next,
                             tokenizer.decode({next}).c_str(), nextLogit);
                for (int i = 0; i < 5; ++i) {
                    const int id = order[i];
                    std::fprintf(stderr, " %d(%s)=%.4f", id,
                                 tokenizer.decode({id}).c_str(), logits[id]);
                }
                std::fprintf(stderr, " e4374=%.4f e1465=%.4f e201=%.4f\n",
                             logits[4374], logits[1465], logits[201]);
            }
        }
        if (!failed && pos < maxContext) {
            std::vector<float> logits;
            if (!model->forward(1, pos, logits)) {
                failed = true;
            } else {
                ++pos;
            }
        }
        if (!output.empty()) {
            std::printf("\n");
            std::fflush(stdout);
        }
        if (std::getenv("DSV41_CHAT_IDS")) {
            std::printf("ids:");
            for (int id : output) {
                std::printf(" %d", id);
            }
            std::printf("\n");
        }
        const auto turnEnd = std::chrono::steady_clock::now();
        if (failed) {
            continue;
        }

        const double totalSeconds = std::chrono::duration<double>(turnEnd - turnStart).count();
        const double prefillSeconds = std::chrono::duration<double>(prefillEnd - turnStart).count();
        const double decodeSeconds = std::chrono::duration<double>(lastTokenTime - prefillEnd).count();
        const CacheSnapshot after = snapshot(*model);

        std::printf("\n");
        printStats(totalSeconds, prefillSeconds, decodeSeconds,
                   static_cast<int>(prompt.size()), static_cast<int>(output.size()),
                   pos, maxContext, delta(before, after),
                   gguf::read_bytes() - turnReadBefore,
                   gguf::read_seconds() - turnReadSecondsBefore);
        if (static_cast<int>(output.size()) >= maxNew) {
            std::printf("（达到单轮生成长度上限）\n\n");
        }
        std::printf("\n");
    }

    if (std::getenv("DSV41_IO_TOP") != nullptr) {
        gguf::dump_read_stats(20);
    }
    return 0;
}
